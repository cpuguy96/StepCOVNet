"""Public-API tests for stepcovnet.generator.selection_audio."""

from __future__ import annotations

import unittest

import numpy as np
from torch import nn

from stepcovnet import beat_tracking
from stepcovnet.generator import arrow_models, selection_audio
from stepcovnet.selection import config as selection_config


class SelectionAudioTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in selection_audio.__all__))
        for sym in selection_audio.__all__:
            self.assertTrue(hasattr(selection_audio, sym), sym)

    def test_preload_chart_build_and_code_filtering(self) -> None:
        mod = nn.Linear(4, 4)
        exp = selection_config.SelectionExperimentConfig(
            dataset=selection_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="none",
            ),
            model=selection_config.SelectionModelConfig(),
            run=selection_config.SelectionRunConfig(),
        )
        wrap = arrow_models.SelectionArrowModelWrapper(model=mod, experiment=exp)
        pre = selection_audio.preload_selection_audio_for_song("song.ogg", wrap)
        self.assertIsNotNone(pre.sel_pair)
        self.assertIsNone(pre.song_audio)

        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        chart = selection_audio.build_selection_chart_for_onsets(
            np.array([0.5, 1.0], dtype=np.float64),
            audio_path="song.ogg",
            bpm=120,
            beat_grid=grid,
            difficulty="challenge",
            meter=10,
            target_density=1.0,
            song_audio=None,
        )
        self.assertEqual(chart.times_sec.shape, (2,))

        times, codes = selection_audio.filter_nonzero_arrow_codes(
            np.array([0.5, 1.0, 1.5]), np.array([0, 1, 4])
        )
        self.assertEqual(times.tolist(), [1.0, 1.5])
        self.assertEqual(codes.tolist(), [1, 4])
        rows = selection_audio.codes_to_note_rows(times, codes)
        self.assertEqual(rows, [("1.0", "0001"), ("1.5", "0010")])
