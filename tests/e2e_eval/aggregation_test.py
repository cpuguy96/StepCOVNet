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
        self.assertIn("lo_hs_12", summary["by_gt_hs_slice"])
        self.assertNotIn("hi_hs_12", summary["by_gt_hs_slice"])

        multi = aggregation.aggregate_mode_results(
            [rec],
            song_chart_counts={"pack/song": [(10, 1.0, 4)]},
            elapsed_sec=1.0,
            n_songs=1,
            seeds=(42, 43),
        )
        self.assertEqual(multi["n_seeds"], 2)
        self.assertAlmostEqual(multi["e2e_score_std"], 0.0)

    def test_by_gt_hs_slice_partitions_hi_and_lo_12pct_charts(self) -> None:
        times = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
        beats = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        lo_codes = np.array([1, 4, 16, 64], dtype=np.int64)  # 0% hold start
        hi_codes = np.array([2, 3, 16, 64], dtype=np.int64)  # 25% hold start (>= 12%)
        recs = []
        for idx, (song_key, codes) in enumerate(
            (("pack/lo_song", lo_codes), ("pack/hi_song", hi_codes))
        ):
            rec = scoring.score_generated_chart(
                times, codes, times, codes, pred_beats=beats, gt_beats=beats
            )
            rec["song_key"] = song_key
            rec["difficulty"] = "hard"
            rec["meter"] = 8 + idx
            rec["seed_value"] = 42
            rec["sm_tick_collisions"] = 0
            rec["sm_quant_mae_ms"] = 0.0
            recs.append(rec)

        summary = aggregation.aggregate_mode_results(
            recs,
            song_chart_counts={
                "pack/lo_song": [(8, 1.0, 4)],
                "pack/hi_song": [(9, 1.0, 4)],
            },
            elapsed_sec=1.0,
            n_songs=2,
            seeds=(42,),
        )
        slices = summary["by_gt_hs_slice"]
        self.assertEqual(slices["hi_hs_12"]["n_charts"], 1)
        self.assertEqual(slices["lo_hs_12"]["n_charts"], 1)
        self.assertAlmostEqual(slices["hi_hs_12"]["gt_hold_start_rate"], 0.25, places=6)
        self.assertAlmostEqual(slices["lo_hs_12"]["gt_hold_start_rate"], 0.0, places=6)
        self.assertAlmostEqual(slices["hi_hs_12"]["matched_hold_f1"], 1.0, places=6)
        self.assertGreater(slices["hi_hs_12"]["e2e_score"], 0.9)
        self.assertIn("max_unpunctuated_tap_run", summary)
        self.assertIn("gt_viterbi_flow_cost", summary)
        self.assertIsNone(summary["hold_sustain_db"])

        # Non-None and NaN optional musicality fields aggregate cleanly.
        recs[0]["hold_sustain_db"] = 0.8
        recs[1]["hold_sustain_db"] = float("nan")
        summary2 = aggregation.aggregate_mode_results(
            recs,
            song_chart_counts={
                "pack/lo_song": [(8, 1.0, 4)],
                "pack/hi_song": [(9, 1.0, 4)],
            },
            elapsed_sec=1.0,
            n_songs=2,
            seeds=(42,),
        )
        self.assertAlmostEqual(summary2["hold_sustain_db"], 0.8)
