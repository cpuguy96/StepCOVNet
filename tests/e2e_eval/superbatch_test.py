"""Public-API tests for stepcovnet.e2e_eval.superbatch."""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from stepcovnet import beat_tracking, generator
from stepcovnet.e2e_eval import superbatch, types


class SuperbatchTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in superbatch.__all__))
        for sym in superbatch.__all__:
            self.assertTrue(hasattr(superbatch, sym), sym)

    def test_evaluate_song_and_superbatch_mocked(self) -> None:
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
        timings = {"stage2_s": 0.0, "scoring_s": 0.0, "mode_elapsed:e2e": 0.0}
        records: dict[str, list[dict[str, object]]] = {"e2e": []}
        counts: dict[str, dict[str, list[tuple[int, float, int]]]] = {
            "e2e": {"pack/s": []}
        }

        decoded = [
            (np.array([0.5, 1.0], dtype=np.float64), np.array([1, 4], dtype=np.int64))
        ]
        with mock.patch.object(
            generator, "decode_pack_arrows_for_onsets", return_value=decoded
        ):
            _, n_flat, max_steps, _, _ = superbatch.evaluate_song_with_decoding(
                song,
                modes=("e2e",),
                cfg=types.E2eDecodingConfig(),
                seed_list=(42,),
                grids_by_mode={"e2e": grid},
                onsets_by_mode={"e2e": [np.array([0.5, 1.0], dtype=np.float64)]},
                preloaded=preloaded,
                arrow_model=object(),
                timings=timings,
                records_by_mode=records,  # type: ignore[arg-type]
                counts_by_mode=counts,
            )
        self.assertEqual(n_flat, 1)
        self.assertEqual(max_steps, 2)
        self.assertEqual(len(records["e2e"]), 1)
