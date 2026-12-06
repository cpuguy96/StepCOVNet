"""Public-API tests for stepcovnet.generator.pipeline."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
from torch import nn

from stepcovnet import beat_tracking, generator
from stepcovnet.generator import arrow_models, pipeline
from stepcovnet.selection import config as selection_config
from stepcovnet.selection import evaluation as selection_eval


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
                generator.beat_tracking,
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
