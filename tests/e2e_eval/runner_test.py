"""Public-API tests for stepcovnet.e2e_eval.runner."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from stepcovnet import beat_tracking, generator
from stepcovnet.e2e_eval import runner, types


class RunnerTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in runner.__all__))
        for sym in runner.__all__:
            self.assertTrue(hasattr(runner, sym), sym)

    def test_evaluate_e2e_pipeline_oracle_onsets_mocked(self) -> None:
        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 2.5, 0.5, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        chart = types.E2eChartGroundTruth(
            song_key="pack/s",
            normalized_id="s",
            difficulty="challenge",
            meter=10,
            gt_times_sec=np.array([0.5, 1.0], dtype=np.float64),
            gt_arrow_codes=np.array([1, 4], dtype=np.int64),
            n_gt_beats=5,
            target_density=0.5,
            gt_beats=np.array([1.0, 2.0], dtype=np.float64),
        )
        song = types.E2eSongGroup(
            song_key="pack/s",
            normalized_id="s",
            audio_path="s.ogg",
            oracle_grid=grid,
            gt_bpm=120.0,
            charts=(chart,),
        )
        preloaded = generator.PreloadedSelectionAudio(
            sel_pair=None,
            sel_ens=None,
            song_audio=None,
            song_audio_map=None,
        )
        decoded = [
            (np.array([0.5, 1.0], dtype=np.float64), np.array([1, 4], dtype=np.int64))
        ]
        with (
            mock.patch.object(
                generator, "preload_selection_audio_for_song", return_value=preloaded
            ),
            mock.patch.object(
                generator, "decode_pack_arrows_for_onsets", return_value=decoded
            ),
        ):
            report = runner.evaluate_e2e_pipeline(
                [song],
                onset_model=object(),
                arrow_model=object(),
                modes=(types.MODE_ORACLE_ONSETS,),
                run_name="unit",
            )
        self.assertEqual(report["schema_version"], types.SCHEMA_VERSION)
        self.assertEqual(report["n_songs"], 1)
        self.assertIn(types.MODE_ORACLE_ONSETS, report["modes"])
