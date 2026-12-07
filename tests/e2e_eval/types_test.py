from __future__ import annotations

import unittest

import numpy as np

from stepcovnet import beat_tracking, e2e_eval
from stepcovnet.e2e_eval import types


class TypesTest(unittest.TestCase):
    def test_public_only_all_exports_and_hash(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in types.__all__))
        for sym in types.__all__:
            self.assertTrue(hasattr(types, sym), sym)
        self.assertTrue(all(not s.startswith("_") for s in e2e_eval.__all__))

        d1 = types.hash_cache_key(["song_a", "e2e", "auto"])
        d2 = types.hash_cache_key(["song_a", "e2e", "auto"])
        d3 = types.hash_cache_key(["song_b", "e2e", "auto"])
        self.assertEqual(len(d1), 24)
        self.assertEqual(d1, d2)
        self.assertNotEqual(d1, d3)

    def test_dataclasses_and_defaults(self) -> None:
        grid = beat_tracking.BeatGrid(
            beat_times=np.array([0.0, 0.5, 1.0], dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        gt = types.E2eChartGroundTruth(
            song_key="pack/song",
            normalized_id="song",
            difficulty="challenge",
            meter=10,
            gt_times_sec=np.array([0.5], dtype=np.float64),
            gt_arrow_codes=np.array([1], dtype=np.int64),
            n_gt_beats=3,
            target_density=0.5,
            gt_beats=np.array([1.0], dtype=np.float64),
        )
        song = types.E2eSongGroup(
            song_key="pack/song",
            normalized_id="song",
            audio_path="song.ogg",
            oracle_grid=grid,
            gt_bpm=120.0,
            charts=(gt,),
        )
        cfg = types.E2eDecodingConfig()
        self.assertEqual(song.gt_bpm, 120.0)
        self.assertEqual(cfg.beat_tracker, beat_tracking.TRACKER_AUTO)
        self.assertEqual(cfg.selection_hold_bias, 0.0)
        self.assertEqual(cfg.selection_crossover_penalty, 0.0)
        self.assertEqual(cfg.selection_crossover_deadband, 0.0)
        self.assertEqual(cfg.selection_s1_hold_rate_control, 0.0)
        self.assertEqual(cfg.selection_s1_hold_rc_gate, 0.0)
        self.assertEqual(types.SCHEMA_VERSION, "e2e_eval_v1")
