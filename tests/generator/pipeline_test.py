from __future__ import annotations

import pathlib
import unittest
from unittest import mock

import numpy as np
from torch import nn

from stepcovnet import beat_tracking, generator
from stepcovnet.generator import arrow_models, cli, pipeline, selection_decode
from stepcovnet.stage1 import inference as stage1_inference
from stepcovnet.stage2 import config as selection_config
from stepcovnet.stage2 import evaluation as selection_eval
from stepcovnet.stage2.evaluation import hold_lookahead_biomech


class PipelineTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in pipeline.__all__))
        for sym in pipeline.__all__:
            self.assertTrue(hasattr(pipeline, sym), sym)

    def test_safe_preview_and_generate_output_data_mocked(self) -> None:
        self.assertEqual(
            pipeline.safe_estimate_sample_preview("does_not_exist.ogg", None),
            (0.0, 15.0),
        )

        class _FakeOnset(nn.Module):
            audio_feature_type = "mert"
            n_enc_layers = 1

            def forward_logits(self, x: object) -> object:
                return x

        exp = selection_config.SelectionExperimentConfig(
            dataset=selection_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="none",
            ),
            model=selection_config.SelectionModelConfig(),
            run=selection_config.SelectionRunConfig(),
        )
        arrow_wrap = arrow_models.SelectionArrowModelWrapper(
            model=nn.Linear(4, 4), experiment=exp
        )
        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        with (
            mock.patch.object(
                generator.stage1_inference,
                "predict_itgpt_onsets_from_audio",
                return_value=(np.array([0.5, 1.0], dtype=np.float64), grid),
                autospec=True,
            ),
            mock.patch.object(
                selection_eval,
                "generate_chart_autoregressive",
                return_value=np.array([1, 4], dtype=np.int64),
                autospec=True,
            ),
        ):
            out = generator.generate_output_data(
                audio_path="song.ogg",
                song_title="Toy",
                onset_model=_FakeOnset(),
                arrow_model=arrow_wrap,
            )
        self.assertEqual(out.title, "Toy")
        self.assertEqual(out.bpm, 120)
        self.assertEqual(out.notes["Challenge"], [("0.5", "0001"), ("1.0", "0010")])

        # Verify generate_output_data forwards selection_note_kind_temperature,
        # s1_slot_probs gating, per-diff prior, and rate-control bands.
        captured_kw: dict[str, object] = {}

        def _fake_single_onsets(*_a: object, **kw: object) -> tuple[np.ndarray, object]:
            if isinstance(kw.get("out_hold_probs"), dict):
                kw["out_hold_probs"]["hold_start_probs"] = np.array(
                    [0.6, 0.6], dtype=np.float32
                )
            if isinstance(kw.get("out_slot_probs"), dict):
                kw["out_slot_probs"]["slot_probs"] = np.array(
                    [0.50, 0.95], dtype=np.float32
                )
            return np.array([0.5, 1.0], dtype=np.float64), grid

        def _fake_gen_ar(
            _m: object, _ch: object, _exp: object, **kw: object
        ) -> np.ndarray:
            captured_kw.update(kw)
            return np.array([1, 4], dtype=np.int64)

        with (
            mock.patch.object(
                generator.stage1_inference,
                "predict_itgpt_onsets_from_audio",
                side_effect=_fake_single_onsets,
                autospec=True,
            ),
            mock.patch.object(
                selection_eval,
                "generate_chart_autoregressive",
                side_effect=_fake_gen_ar,
                autospec=True,
            ),
        ):
            generator.generate_output_data(
                audio_path="song.ogg",
                song_title="Toy",
                onset_model=_FakeOnset(),
                arrow_model=arrow_wrap,
                selection_note_kind_temperature=0.55,
                selection_s1_hold_prior_per_diff=True,
                selection_s1_slot_prob_gate=0.80,
                selection_rate_control_bands="cp0",
                selection_s1_hold_rate_control=0.75,
                selection_s1_hold_rc_gate=0.05,
            )
        self.assertAlmostEqual(float(captured_kw["note_kind_temperature"]), 0.55)
        self.assertAlmostEqual(float(captured_kw["s1_hold_prior_center"]), 0.25)
        self.assertAlmostEqual(float(captured_kw["s1_hold_rate_control"]), 0.75)
        self.assertAlmostEqual(float(captured_kw["s1_hold_rc_gate"]), 0.05)

        with self.assertRaises(ValueError):
            generator.generate_output_data(
                audio_path="song.ogg",
                onset_model=_FakeOnset(),
                arrow_model=arrow_wrap,
                selection_note_kind_temperature=0.0,
            )

        # s1_hold_end_probs / s1_hold_end_alpha / s1_hold_end_center roundtrip.
        captured_he_kw: dict[str, object] = {}
        captured_he_chart: list[object] = []
        captured_stream_damp: list[tuple[float, float]] = []

        def _fake_single_he(*_a: object, **kw: object) -> tuple[np.ndarray, object]:
            if isinstance(kw.get("out_hold_probs"), dict):
                kw["out_hold_probs"]["hold_start_probs"] = np.array(
                    [0.6, 0.6], dtype=np.float32
                )
                kw["out_hold_probs"]["hold_end_probs"] = np.array(
                    [0.35, 0.91], dtype=np.float32
                )
            return np.array([0.5, 1.0], dtype=np.float64), grid

        def _fake_gen_he(
            _m: object, ch: object, _exp: object, **kw: object
        ) -> np.ndarray:
            captured_he_chart.append(ch)
            captured_he_kw.update(kw)
            captured_stream_damp.append(
                selection_eval.sampling.get_active_stream_jump_damping()
            )
            return np.array([1, 4], dtype=np.int64)

        with (
            mock.patch.object(
                generator.stage1_inference,
                "onset_model_supports_hold_end_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                generator.stage1_inference,
                "predict_itgpt_onsets_from_audio",
                side_effect=_fake_single_he,
                autospec=True,
            ),
            mock.patch.object(
                selection_eval,
                "generate_chart_autoregressive",
                side_effect=_fake_gen_he,
                autospec=True,
            ),
        ):
            generator.generate_output_data(
                audio_path="song.ogg",
                song_title="Toy",
                onset_model=_FakeOnset(),
                arrow_model=arrow_wrap,
                s1_hold_end_alpha=1.5,
                s1_hold_end_center=0.68,
                selection_stream_jump_damping=0.5,
            )
        self.assertAlmostEqual(float(captured_he_kw["s1_hold_end_alpha"]), 1.5)
        self.assertAlmostEqual(float(captured_he_kw["s1_hold_end_center"]), 0.68)
        self.assertEqual(len(captured_stream_damp), 1)
        self.assertAlmostEqual(captured_stream_damp[0][0], 0.5)
        self.assertEqual(
            selection_eval.sampling.get_active_stream_jump_damping()[0], 0.0
        )
        np.testing.assert_allclose(
            captured_he_chart[0].s1_hold_end_probs,  # type: ignore[attr-defined]
            np.array([0.35, 0.91], dtype=np.float32),
        )

    def test_phase1f_beam_config_wiring_cli_pipeline_and_pack(self) -> None:
        class _FakeOnset(nn.Module):
            audio_feature_type = "mert"
            n_enc_layers = 1

            def forward_logits(self, x: object) -> object:
                return x

        exp = selection_config.SelectionExperimentConfig(
            dataset=selection_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="none",
            ),
            model=selection_config.SelectionModelConfig(),
            run=selection_config.SelectionRunConfig(),
        )
        arrow_wrap = arrow_models.SelectionArrowModelWrapper(
            model=nn.Linear(4, 4), experiment=exp
        )
        ens_wrap = arrow_models.SelectionEnsembleArrowModelWrapper(
            members=(arrow_wrap, arrow_wrap), weights=(0.5, 0.5), blend_mode="probs"
        )
        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        preset = stage1_inference.DifficultyPreset(
            name="Challenge", meter=10, target_density=2.0
        )
        expected_cfg = hold_lookahead_biomech.LookaheadBeamConfig(
            beam_note_kind_temperature=0.85,
            trigger_kinds=True,
            diverse_kinds=True,
            biomech_weight=0.6,
            beam_motif_alpha=0.25,
        )

        # 1. Single-chart pipeline path: default-off vs enabled.
        single_calls: list[dict[str, object]] = []
        with (
            mock.patch.object(
                generator.stage1_inference,
                "predict_itgpt_onsets_from_audio",
                return_value=(np.array([0.5, 1.0], dtype=np.float64), grid),
                autospec=True,
            ),
            mock.patch.object(
                selection_decode,
                "predict_selection_arrows_for_onsets",
                side_effect=lambda *_a, **kw: (
                    single_calls.append(kw) or [("0.5", "0001"), ("1.0", "0010")]
                ),
                autospec=True,
            ),
        ):
            generator.generate_output_data(
                audio_path="song.ogg",
                onset_model=_FakeOnset(),
                arrow_model=arrow_wrap,
                selection_hold_lookahead=2,
            )
            generator.generate_output_data(
                audio_path="song.ogg",
                onset_model=_FakeOnset(),
                arrow_model=arrow_wrap,
                selection_hold_lookahead=2,
                selection_hold_lookahead_beam_t_nk=0.85,
                selection_hold_lookahead_trigger_kinds=True,
                selection_hold_lookahead_diverse_kinds=True,
                selection_hold_lookahead_biomech_w=0.6,
                selection_hold_lookahead_motif_alpha=0.25,
            )
        self.assertIsNone(single_calls[0]["beam_note_kind_temperature"])
        self.assertFalse(single_calls[0]["trigger_kinds"])
        self.assertEqual(single_calls[0]["biomech_weight"], 0.0)
        self.assertEqual(single_calls[1]["beam_note_kind_temperature"], 0.85)
        self.assertTrue(single_calls[1]["trigger_kinds"])
        self.assertTrue(single_calls[1]["diverse_kinds"])
        self.assertEqual(single_calls[1]["biomech_weight"], 0.6)
        self.assertEqual(single_calls[1]["beam_motif_alpha"], 0.25)

        # 2. Pack path (solo lookahead + ensemble): None default-off, exact cfg enabled.
        pack_calls: list[dict[str, object]] = []
        with (
            mock.patch.object(
                generator.stage1_inference,
                "predict_itgpt_pack_from_audio",
                return_value=(
                    {"Challenge": np.array([0.5, 1.0], dtype=np.float64)},
                    grid,
                ),
                autospec=True,
            ),
            mock.patch.object(
                selection_eval,
                "generate_charts_ensemble_autoregressive_batched",
                side_effect=lambda *_a, **kw: (
                    pack_calls.append(kw) or [np.array([1, 4], dtype=np.int64)]
                ),
                autospec=True,
            ),
        ):
            generator.generate_output_data(
                audio_path="song.ogg",
                onset_model=_FakeOnset(),
                arrow_model=arrow_wrap,
                difficulties=[preset],
                selection_hold_lookahead=2,
                selection_mbr_beam=4,
            )
            generator.generate_output_data(
                audio_path="song.ogg",
                onset_model=_FakeOnset(),
                arrow_model=arrow_wrap,
                difficulties=[preset],
                selection_hold_lookahead=2,
                selection_mbr_beam=4,
                selection_hold_lookahead_beam_t_nk=0.85,
                selection_hold_lookahead_trigger_kinds=True,
                selection_hold_lookahead_diverse_kinds=True,
                selection_hold_lookahead_biomech_w=0.6,
                selection_hold_lookahead_motif_alpha=0.25,
            )
            generator.generate_output_data(
                audio_path="song.ogg",
                onset_model=_FakeOnset(),
                arrow_model=ens_wrap,
                difficulties=[preset],
                selection_hold_lookahead=2,
                selection_mbr_beam=4,
                selection_hold_lookahead_beam_t_nk=0.85,
                selection_hold_lookahead_trigger_kinds=True,
                selection_hold_lookahead_diverse_kinds=True,
                selection_hold_lookahead_biomech_w=0.6,
                selection_hold_lookahead_motif_alpha=0.25,
            )
        self.assertIsNone(pack_calls[0]["beam_config"])
        self.assertEqual(pack_calls[1]["beam_config"], expected_cfg)
        self.assertEqual(pack_calls[2]["beam_config"], expected_cfg)

        # 3. generator.cli validates and forwards all 5 Phase 1F flags.
        cli_calls: list[dict[str, object]] = []
        with (
            mock.patch.object(
                cli.wsl_gpu, "guard_pytorch_gpu_job", return_value=None, autospec=True
            ),
            mock.patch.object(
                cli.pretrained,
                "resolve_onset_model_path",
                return_value="s1.pt",
                autospec=True,
            ),
            mock.patch.object(
                cli.pretrained,
                "resolve_arrow_model_path",
                return_value="s2.pt",
                autospec=True,
            ),
            mock.patch.object(
                cli, "_load_onset_model_auto", return_value=_FakeOnset(), autospec=True
            ),
            mock.patch.object(
                generator,
                "load_arrow_model_auto",
                return_value=arrow_wrap,
                autospec=True,
            ),
            mock.patch.object(
                generator,
                "generate_output_data",
                side_effect=lambda **kw: (
                    cli_calls.append(kw)
                    or generator.OutputData(
                        title="T",
                        bpm=120,
                        notes={"Challenge": [("0.5", "0001")]},
                        offset=0.0,
                        beat_grid=grid,
                    )
                ),
                autospec=True,
            ),
            mock.patch.object(pathlib.Path, "open", mock.mock_open()),
        ):
            rc = cli.main(
                [
                    "--audio_path",
                    "song.ogg",
                    "--output_file",
                    "out.txt",
                    "--selection_hold_lookahead",
                    "2",
                    "--selection_hold_lookahead_beam_t_nk",
                    "0.85",
                    "--selection_hold_lookahead_trigger_kinds",
                    "--selection_hold_lookahead_diverse_kinds",
                    "--selection_hold_lookahead_biomech_w",
                    "0.6",
                    "--selection_hold_lookahead_motif_alpha",
                    "0.25",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertEqual(cli_calls[0]["selection_hold_lookahead_beam_t_nk"], 0.85)
        self.assertTrue(cli_calls[0]["selection_hold_lookahead_trigger_kinds"])
        self.assertTrue(cli_calls[0]["selection_hold_lookahead_diverse_kinds"])
        self.assertEqual(cli_calls[0]["selection_hold_lookahead_biomech_w"], 0.6)
        self.assertEqual(cli_calls[0]["selection_hold_lookahead_motif_alpha"], 0.25)

        with self.assertRaises(SystemExit):
            cli.main(
                [
                    "--audio_path",
                    "song.ogg",
                    "--output_file",
                    "out.txt",
                    "--selection_hold_lookahead_biomech_w",
                    "-1.0",
                ]
            )


class PipelinePackAndCliCoverageTest(unittest.TestCase):
    def test_safe_preview_existing_file_ok_and_error(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            audio = pathlib.Path(td) / "a.ogg"
            audio.write_bytes(b"stub")
            with mock.patch.object(
                beat_tracking,
                "estimate_sample_preview",
                return_value=(12.5, 10.0),
                autospec=True,
            ):
                self.assertEqual(
                    pipeline.safe_estimate_sample_preview(str(audio), None),
                    (12.5, 10.0),
                )
            with mock.patch.object(
                beat_tracking,
                "estimate_sample_preview",
                side_effect=RuntimeError("boom"),
                autospec=True,
            ):
                self.assertEqual(
                    pipeline.safe_estimate_sample_preview(str(audio), None),
                    (0.0, 15.0),
                )

    def test_pipeline_single_and_pack_optional_branches(self) -> None:
        from stepcovnet.beat_tracking import onset_envelope
        from stepcovnet.generator import (
            intro_holds,
            intro_notes,
            pipeline_pack,
            selection_audio,
            sm_format,
        )

        class _FakeOnset(nn.Module):
            audio_feature_type = "mert"
            n_enc_layers = 1

            def forward_logits(self, x: object) -> object:
                return x

        exp = selection_config.SelectionExperimentConfig(
            dataset=selection_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="none",
            ),
            model=selection_config.SelectionModelConfig(),
            run=selection_config.SelectionRunConfig(),
        )
        arrow_wrap = arrow_models.SelectionArrowModelWrapper(
            model=nn.Linear(2, 2), experiment=exp
        )
        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        fake_preloaded = selection_audio.PreloadedSelectionAudio(
            sel_pair=(arrow_wrap.model, exp),
            sel_ens=None,
            song_audio=None,
            song_audio_map=None,
        )
        # Invalid blend / hmm alpha (367, 373).
        with self.assertRaises(ValueError):
            pipeline.generate_output_data(
                audio_path="a.ogg",
                song_title="T",
                bpm=120,
                onset_model=_FakeOnset(),
                arrow_model=arrow_wrap,
                s1_beat_vocab_blend_weight=-0.1,
            )
        with self.assertRaises(ValueError):
            pipeline.generate_output_data(
                audio_path="a.ogg",
                song_title="T",
                bpm=120,
                onset_model=_FakeOnset(),
                arrow_model=arrow_wrap,
                s1_beat_hmm_alpha=1.5,
            )

        # Single-chart path with all optional s1 kwargs + intro_notes + intro_holds.
        def _fake_single_predict(
            audio_path: str,
            model: object,
            **kwargs: object,
        ) -> tuple[np.ndarray, beat_tracking.BeatGrid]:
            del audio_path, model
            hp = kwargs.get("out_hold_probs")
            if isinstance(hp, dict):
                hp["hold_start_probs"] = np.array([0.2, 0.3], dtype=np.float32)
                hp["hold_end_probs"] = np.array([0.1, 0.4], dtype=np.float32)
            jp = kwargs.get("out_jump_probs")
            if isinstance(jp, dict):
                jp["jump_probs"] = np.array([0.1, 0.2], dtype=np.float32)
            sp = kwargs.get("out_slot_probs")
            if isinstance(sp, dict):
                sp["slot_probs"] = np.array([0.8, 0.9], dtype=np.float32)
            return np.array([0.5, 1.0], dtype=np.float64), grid

        with (
            mock.patch.object(
                stage1_inference,
                "onset_model_supports_hold_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "onset_model_supports_hold_end_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "onset_model_supports_jump_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_onsets_from_audio",
                side_effect=_fake_single_predict,
                autospec=True,
            ),
            mock.patch.object(
                intro_notes,
                "prepend_intro_onsets_to_pack",
                autospec=True,
            ),
            mock.patch.object(
                onset_envelope,
                "load_audio_rms_envelope",
                return_value=(
                    np.zeros(4, dtype=np.float32),
                    np.linspace(0.0, 1.0, 4, dtype=np.float64),
                ),
                autospec=True,
            ),
            mock.patch.object(
                intro_holds,
                "prepend_intro_holds_to_rows",
                side_effect=lambda rows, **kw: rows,
                autospec=True,
            ),
            mock.patch.object(
                pipeline,
                "predict_notes_for_onsets",
                return_value=[("0.500", "1000")],
                autospec=True,
            ),
            mock.patch.object(
                selection_audio,
                "preload_selection_audio_for_song",
                return_value=fake_preloaded,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "resolve_stage1_beat_hmm_params",
                return_value=object(),
                autospec=True,
            ),
        ):
            out_single = pipeline.generate_output_data(
                audio_path="a.ogg",
                song_title="T",
                bpm=120,
                onset_model=_FakeOnset(),
                arrow_model=arrow_wrap,
                selection_s1_hold_prior_alpha=1.0,
                s1_hold_end_alpha=0.5,
                selection_s1_jump_prior_alpha=0.5,
                selection_s1_slot_prob_gate=0.2,
                s1_beat_hmm_alpha=0.2,
                s1_beat_card_weight=0.1,
                s1_riff_boost=0.2,
                s1_vocal_boost=0.2,
                intro_notes=True,
                intro_holds=True,
            )
            # Also cover intro_notes=True when Stage-1 returns no optional prob dicts (624->626..630->633).
            out_single_plain = pipeline.generate_output_data(
                audio_path="a.ogg",
                song_title="T",
                bpm=120,
                onset_model=_FakeOnset(),
                arrow_model=arrow_wrap,
                selection_s1_hold_prior_alpha=0.0,
                s1_hold_end_alpha=0.0,
                selection_s1_jump_prior_alpha=0.0,
                selection_s1_slot_prob_gate=0.0,
                intro_notes=True,
            )
        self.assertIsInstance(out_single, sm_format.OutputData)
        self.assertIsInstance(out_single_plain, sm_format.OutputData)

        # Pack path helper kwargs.
        from stepcovnet.core import audio_metadata

        diff_pair = (
            stage1_inference.DifficultyPreset("Easy", 5, 2.0),
            stage1_inference.DifficultyPreset("Challenge", 10, 5.0),
        )
        base_pack_kw: dict[str, object] = {
            "audio_path": "a.ogg",
            "resolved_title": "T",
            "meta": audio_metadata.AudioMetadata(),
            "bpm": 120,
            "onset_model": _FakeOnset(),
            "arrow_model": arrow_wrap,
            "s1_mod": stage1_inference,
            "preload_fn": lambda *a, **kw: fake_preloaded,
            "sample_preview_fn": lambda *a, **kw: (0.0, 15.0),
            "difficulties": diff_pair,
            "beat_tracker": "auto",
            "snap_beats": True,
            "threshold": 0.5,
            "use_mert_cache": False,
            "s1_bar_phase_tta": False,
            "s1_blend_w": 0.0,
            "s1_hmm_a": 0.0,
            "hmm_params": None,
            "s1_card_w": 0.0,
            "s1_clamp_band": 0.0,
            "s1_clamp_max_shift": 0.0,
            "s1_gap4_cap": 0.0,
            "quiet_rel_db": None,
            "quiet_win": 1.0,
            "s1_riff_boost": 0.0,
            "s1_vocal_boost": 0.0,
            "selection_greedy": True,
            "selection_temperature": 1.0,
            "selection_top_p": 1.0,
            "selection_kind_preserving_top_p": False,
            "selection_hold_bias": 0.0,
            "selection_rep_penalty": 1.0,
            "selection_rate_control": False,
            "selection_crossover_penalty": 0.0,
            "selection_crossover_deadband": 0.0,
            "selection_doublestep_penalty": 0.0,
            "selection_s1_hold_prior_alpha": 0.0,
            "selection_s1_hold_prior_center": 0.5,
            "selection_s1_hold_prior_per_diff": False,
            "selection_s1_hold_prior_jump_guard": "none",
            "s1_hold_end_alpha": 0.0,
            "s1_hold_end_center": 0.5,
            "selection_s1_jump_prior_alpha": 0.0,
            "selection_s1_jump_prior_center": 0.5,
            "selection_s1_slot_prob_gate": 0.0,
            "selection_s1_slot_prob_gate_width": 0.1,
            "band_mode": "v4",
            "s1_rc_strength": 0.0,
            "s1_rc_gate": 0.0,
            "selection_note_kind_temperature": 1.0,
            "selection_precision": "fp32",
            "compile_selection_step": False,
            "h_la": 0,
            "k_la": 1,
            "mode_la": "mbr",
            "margin_la": 0.0,
            "selection_hold_lookahead_diverse_hold_states": False,
            "beam_config": None,
            "intro_holds": False,
            "intro_notes": False,
            "selection_motif_alpha": 0.0,
            "selection_roll_threshold": 0.5,
            "seed": 0,
        }
        with self.assertRaises(ValueError):
            pipeline_pack.generate_pack_output_data(
                **{**base_pack_kw, "difficulties": ()}  # type: ignore[arg-type]
            )

        def _fake_pack_no_var_kw(
            audio_path: str,
            model: object,
            *,
            difficulties: object,
            beat_tracker: object,
            snap_beats: bool,
            threshold: float,
            use_mert_cache: bool,
            device: object,
            out_hold_probs: dict[str, np.ndarray] | None = None,
            out_hold_end_probs: dict[str, np.ndarray] | None = None,
            out_jump_probs: dict[str, np.ndarray] | None = None,
            out_slot_probs: dict[str, np.ndarray] | None = None,
            beat_hmm_params: object = None,
            s1_beat_hmm_alpha: float = 0.0,
            s1_beat_card_weight: float = 0.0,
            s1_riff_boost: float = 0.0,
            s1_vocal_boost: float = 0.0,
        ) -> tuple[dict[str, np.ndarray], beat_tracking.BeatGrid]:
            del (
                audio_path,
                model,
                difficulties,
                beat_tracker,
                snap_beats,
                threshold,
                use_mert_cache,
                device,
                beat_hmm_params,
                s1_beat_hmm_alpha,
                s1_beat_card_weight,
                s1_riff_boost,
                s1_vocal_boost,
            )
            for name in ("Easy", "Challenge"):
                if out_hold_probs is not None:
                    out_hold_probs[name] = np.array([0.2], dtype=np.float32)
                if out_hold_end_probs is not None:
                    out_hold_end_probs[name] = np.array([0.3], dtype=np.float32)
                if out_jump_probs is not None:
                    out_jump_probs[name] = np.array([0.1], dtype=np.float32)
                if out_slot_probs is not None:
                    out_slot_probs[name] = np.array([0.9], dtype=np.float32)
            return {
                "Easy": np.array([0.5], dtype=np.float64),
                "Challenge": np.array([0.5], dtype=np.float64),
            }, grid

        with (
            mock.patch.object(
                stage1_inference,
                "onset_model_supports_hold_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "onset_model_supports_hold_end_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "onset_model_supports_jump_probs",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                side_effect=_fake_pack_no_var_kw,
                autospec=True,
            ),
            mock.patch.object(
                pipeline_pack.inspect,
                "signature",
                side_effect=ValueError("no sig"),
                autospec=True,
            ),
            mock.patch.object(
                intro_notes,
                "prepend_intro_onsets_to_pack",
                autospec=True,
            ),
            mock.patch.object(
                onset_envelope,
                "load_audio_rms_envelope",
                return_value=(
                    np.zeros(4, dtype=np.float32),
                    np.linspace(0.0, 1.0, 4, dtype=np.float64),
                ),
                autospec=True,
            ),
            mock.patch.object(
                intro_holds,
                "prepend_intro_holds_to_rows",
                side_effect=lambda rows, **kw: rows,
                autospec=True,
            ),
            mock.patch.object(
                selection_eval,
                "generate_charts_autoregressive_batched",
                side_effect=lambda *a, **kw: [
                    np.array([1], dtype=np.int64) for _ in a[1]
                ],
                autospec=True,
            ),
            mock.patch.object(
                selection_eval,
                "predict_chart_roll_probs",
                return_value=None,
                autospec=True,
            ),
        ):
            out_pack = pipeline_pack.generate_pack_output_data(
                **{
                    **base_pack_kw,
                    "s1_hmm_a": 0.2,
                    "hmm_params": object(),
                    "s1_card_w": 0.1,
                    "s1_riff_boost": 0.2,
                    "s1_vocal_boost": 0.2,
                    "intro_notes": True,
                    "intro_holds": True,
                    "selection_s1_hold_prior_alpha": 1.0,
                    "selection_s1_hold_prior_per_diff": True,
                    "s1_hold_end_alpha": 0.5,
                    "selection_s1_jump_prior_alpha": 0.5,
                    "selection_s1_slot_prob_gate": 0.2,
                }  # type: ignore[arg-type]
            )
        self.assertIn("Easy", out_pack.notes)

        fake_ens = arrow_models.SelectionEnsembleArrowModelWrapper(
            members=(arrow_wrap,), weights=(1.0,), blend_mode="logits"
        )
        ens_preloaded = selection_audio.PreloadedSelectionAudio(
            sel_pair=None,
            sel_ens=fake_ens,
            song_audio=None,
            song_audio_map={selection_audio.selection_audio_cache_key(exp): None},
        )
        with (
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                new=_fake_pack_no_var_kw,
            ),
            mock.patch.object(
                selection_eval,
                "generate_charts_ensemble_autoregressive_batched",
                side_effect=lambda *a, **kw: [
                    np.array([1], dtype=np.int64) for _ in a[1]
                ],
                autospec=True,
            ),
            mock.patch.object(
                selection_eval,
                "predict_chart_roll_probs",
                return_value=None,
                autospec=True,
            ),
            mock.patch.object(
                arrow_models,
                "model_device",
                return_value="cpu",
                autospec=True,
            ),
        ):
            pipeline_pack.generate_pack_output_data(
                **{
                    **base_pack_kw,
                    "selection_s1_hold_prior_alpha": 1.0,
                    "selection_s1_hold_prior_per_diff": True,
                    "h_la": 2,
                    "k_la": 2,
                }  # type: ignore[arg-type]
            )
            pipeline_pack.generate_pack_output_data(
                **{
                    **base_pack_kw,
                    "preload_fn": lambda *a, **kw: ens_preloaded,
                    "selection_s1_hold_prior_alpha": 1.0,
                    "selection_s1_hold_prior_per_diff": True,
                }  # type: ignore[arg-type]
            )

        with (
            mock.patch.object(
                stage1_inference,
                "predict_itgpt_pack_from_audio",
                return_value=({"Easy": np.zeros((0,), dtype=np.float64)}, grid),
                autospec=True,
            ),
            self.assertRaises(ValueError),
        ):
            pipeline_pack.generate_pack_output_data(
                **{
                    **base_pack_kw,
                    "difficulties": (
                        stage1_inference.DifficultyPreset("Easy", 5, 2.0),
                    ),
                }  # type: ignore[arg-type]
            )

    def test_cli_remaining_error_and_output_dir_branches(self) -> None:
        import io
        import tempfile
        import types
        from contextlib import redirect_stdout

        from stepcovnet.generator import presets as gen_presets
        from stepcovnet.generator import sm_format

        # _is_itgpt_checkpoint (707) and _load_onset_model_auto (720).
        with mock.patch.object(
            stage1_inference, "is_itgpt_checkpoint", return_value=True, autospec=True
        ):
            self.assertTrue(cli._is_itgpt_checkpoint("m.pt"))
        with mock.patch.object(
            stage1_inference,
            "load_onset_model_auto",
            return_value="loaded",
            autospec=True,
        ):
            self.assertEqual(cli._load_onset_model_auto("m.pt", device="cpu"), "loaded")

        # --list_presets when empty (728-732).
        buf = io.StringIO()
        with (
            mock.patch.object(
                gen_presets, "get_default_preset_name", return_value=None, autospec=True
            ),
            mock.patch.object(
                gen_presets, "list_presets", return_value=[], autospec=True
            ),
            redirect_stdout(buf),
        ):
            self.assertEqual(cli.main(["--list_presets"]), 0)
        self.assertIn("No generation presets found", buf.getvalue())

        # Preset missing error (771-772).
        with (
            mock.patch.object(
                gen_presets,
                "load_preset",
                side_effect=FileNotFoundError("no preset"),
                autospec=True,
            ),
            self.assertRaises(SystemExit),
        ):
            cli.main(
                ["--audio_path", "a.ogg", "--output_file", "o.txt", "--preset", "x"]
            )

        # Missing output_file/output_dir (775).
        with self.assertRaises(SystemExit):
            cli.main(["--audio_path", "a.ogg"])

        # Jump weights without onset_model_paths (793-794) and bad count (796-802).
        with self.assertRaises(SystemExit):
            cli.main(
                [
                    "--audio_path",
                    "a.ogg",
                    "--output_file",
                    "o.txt",
                    "--onset_jump_weights",
                    "1.0",
                ]
            )
        with self.assertRaises(SystemExit):
            cli.main(
                [
                    "--audio_path",
                    "a.ogg",
                    "--output_file",
                    "o.txt",
                    "--onset_model_paths",
                    "m1.pt",
                    "m2.pt",
                    "--onset_jump_weights",
                    "1.0",
                ]
            )

        # Invalid stream_jump_damping (815-816) and gate_width (838).
        with self.assertRaises(SystemExit):
            cli.main(
                [
                    "--audio_path",
                    "a.ogg",
                    "--output_file",
                    "o.txt",
                    "--selection_stream_jump_damping",
                    "-1.0",
                ]
            )
        with self.assertRaises(SystemExit):
            cli.main(
                [
                    "--audio_path",
                    "a.ogg",
                    "--output_file",
                    "o.txt",
                    "--selection_s1_slot_prob_gate_width",
                    "0.0",
                ]
            )

        # Preset without --verify_preset_hashes (763->765) + --output_dir only (957->974, 975-981).
        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        out_data = sm_format.OutputData(
            title="Song",
            bpm=120,
            notes={"Challenge": [("0.5", "0001")]},
            offset=0.0,
            beat_grid=grid,
        )
        with tempfile.TemporaryDirectory() as td:
            s1_ckpt = pathlib.Path(td) / "s1.pt"
            s2_ckpt = pathlib.Path(td) / "s2.pt"
            s1_ckpt.write_bytes(b"s1")
            s2_ckpt.write_bytes(b"s2")
            with (
                mock.patch.object(
                    cli.wsl_gpu,
                    "guard_pytorch_gpu_job",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    gen_presets, "load_preset", return_value=object(), autospec=True
                ),
                mock.patch.object(
                    cli.preset_loading, "apply_preset_to_cli_args", autospec=True
                ),
                mock.patch.object(
                    stage1_inference,
                    "load_onset_model_auto",
                    return_value=object(),
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "load_arrow_model_auto",
                    return_value=object(),
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "generate_output_data",
                    return_value=out_data,
                    autospec=True,
                ),
                mock.patch.object(
                    generator,
                    "export_stepmania_song_folder",
                    return_value=types.SimpleNamespace(
                        song_dir=pathlib.Path(td) / "exp"
                    ),
                    autospec=True,
                ),
            ):
                rc = cli.main(
                    [
                        "--audio_path",
                        "song.ogg",
                        "--preset",
                        "p",
                        "--onset_model_path",
                        str(s1_ckpt),
                        "--arrow_model_path",
                        str(s2_ckpt),
                        "--output_dir",
                        td,
                    ]
                )
            self.assertEqual(rc, 0)
