from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.e2e_eval import aggregation, scoring


class AggregationTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in aggregation.__all__))
        for sym in aggregation.__all__:
            self.assertTrue(hasattr(aggregation, sym), sym)

    def test_aggregate_mode_results(self) -> None:
        times = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
        codes = np.array([1, 4, 16, 64], dtype=np.int64)
        beats = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        rec = scoring.score_generated_chart(
            times, codes, times, codes, pred_beats=beats, gt_beats=beats
        )
        rec["song_key"] = "pack/song"
        rec["difficulty"] = "challenge"
        rec["meter"] = 10
        rec["seed_value"] = 42
        rec["sm_tick_collisions"] = 0
        rec["sm_quant_mae_ms"] = 0.0

        summary = aggregation.aggregate_mode_results(
            [rec],
            song_chart_counts={"pack/song": [(10, 1.0, 4)]},
            elapsed_sec=1.0,
            n_songs=1,
            seeds=(42,),
        )
        self.assertEqual(summary["n_songs"], 1)
        self.assertEqual(summary["n_charts"], 1)
        self.assertIn("pack/song", summary["per_song"])
        self.assertIn("challenge", summary["by_difficulty"])
        self.assertIn("pack", summary["by_bundle"])

        multi = aggregation.aggregate_mode_results(
            [rec],
            song_chart_counts={"pack/song": [(10, 1.0, 4)]},
            elapsed_sec=1.0,
            n_songs=1,
            seeds=(42, 43),
        )
        self.assertEqual(multi["n_seeds"], 2)
        self.assertAlmostEqual(multi["e2e_score_std"], 0.0)
