"""Public-API tests for stepcovnet.generator.selection_decode."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

from stepcovnet import beat_tracking
from stepcovnet.generator import selection_decode
from stepcovnet.selection import config as selection_config
from stepcovnet.selection import evaluation as selection_eval


class SelectionDecodeTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in selection_decode.__all__))
        for sym in selection_decode.__all__:
            self.assertTrue(hasattr(selection_decode, sym), sym)

    def test_precision_resolution_and_single_decode_mocked(self) -> None:
        prec, comp = selection_decode.resolve_selection_precision_and_compile(
            torch.device("cpu"), "auto", None
        )
        self.assertIsNone(prec)
        self.assertFalse(comp)

        exp = selection_config.SelectionExperimentConfig(
            dataset=selection_config.SelectionDatasetConfig(
                training_index_path="dummy.json",
                audio_feature_type="none",
            ),
            model=selection_config.SelectionModelConfig(),
            run=selection_config.SelectionRunConfig(),
        )
        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        with mock.patch.object(
            selection_eval,
            "generate_chart_autoregressive",
            return_value=np.array([1, 4], dtype=np.int64),
        ):
            rows = selection_decode.predict_selection_arrows_for_onsets(
                np.array([0.5, 1.0], dtype=np.float64),
                selection_model=nn.Linear(4, 4),
                selection_exp=exp,
                audio_path="song.ogg",
                bpm=120,
                beat_grid=grid,
                difficulty="challenge",
                meter=10,
                target_density=1.0,
                song_audio=None,
                greedy=True,
                temperature=1.0,
                top_p=0.95,
                kind_preserving_top_p=True,
                hold_start_bias=0.0,
                repetition_penalty_base=1.0,
                note_kind_rate_control=False,
                seed=42,
            )
        self.assertEqual(rows, [("0.5", "0001"), ("1.0", "0010")])
