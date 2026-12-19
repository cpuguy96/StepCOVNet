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
