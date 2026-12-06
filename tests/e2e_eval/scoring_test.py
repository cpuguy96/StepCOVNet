"""Public-API tests for stepcovnet.e2e_eval.scoring."""

from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.e2e_eval import scoring


class ScoringTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in scoring.__all__))
        for sym in scoring.__all__:
            self.assertTrue(hasattr(scoring, sym), sym)

    def test_chart_scoring_and_composite_score(self) -> None:
        # Quaternary panel codes for single steps: 1, 4, 16, 64
        times = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
        codes = np.array([1, 4, 16, 64], dtype=np.int64)
        beats = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)

        self.assertEqual(scoring.max_same_panel_streak(np.array([1, 1, 1, 4])), 3)
        self.assertAlmostEqual(
            scoring.jsd_similarity_from_counts(
                np.array([2.0, 2.0]), np.array([2.0, 2.0])
            ),
            1.0,
        )
        rec = scoring.score_generated_chart(
            times, codes, times, codes, pred_beats=beats, gt_beats=beats
        )
        self.assertAlmostEqual(rec["ev_f1_20ms"], 1.0)
        self.assertAlmostEqual(rec["matched_note_kind_acc"], 1.0)

        mono = scoring.compute_pack_monotonicity(
            {"pack/s": [(5, 1.0, 20), (10, 2.0, 40)]}
        )
        self.assertEqual(mono["pack_monotonicity_rate"], 1.0)

        score = scoring.compute_e2e_score(
            {
                **rec,
                "density_ratio": 1.0,
                "n_monotonicity_pairs": 1,
                "pack_monotonicity_rate": 1.0,
                "sm_tick_collisions": 0,
            }
        )
        self.assertGreater(score["e2e_score"], 0.9)
        self.assertTrue(score["guardrails_pass"])
