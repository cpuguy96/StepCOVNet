from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
from torch import nn

from stepcovnet import beat_tracking, generator
from stepcovnet.generator import arrow_models, pipeline
from stepcovnet.stage2 import config as selection_config
from stepcovnet.stage2 import evaluation as selection_eval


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
            ),
            mock.patch.object(
                selection_eval,
                "generate_chart_autoregressive",
                return_value=np.array([1, 4], dtype=np.int64),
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
            ),
            mock.patch.object(
                selection_eval,
                "generate_chart_autoregressive",
                side_effect=_fake_gen_ar,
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
            ),
            mock.patch.object(
                generator.stage1_inference,
                "predict_itgpt_onsets_from_audio",
                side_effect=_fake_single_he,
            ),
            mock.patch.object(
                selection_eval,
                "generate_chart_autoregressive",
                side_effect=_fake_gen_he,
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
