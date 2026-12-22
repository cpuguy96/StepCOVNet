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

    def test_gt_stats_cache_parity_and_streak_vectorized(self) -> None:
        from unittest import mock

        from stepcovnet import beat_tracking
        from stepcovnet.e2e_eval import superbatch, types

        rng = np.random.default_rng(9)
        gt_times = np.array([1.5, 0.5, 1.0, 2.0, 2.5], dtype=np.float64)
        gt_codes = np.array([16, 1, 1, 64, 5], dtype=np.int64)
        gt_beats = gt_times * 2.0
        pred_times = np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float64)
        pred_codes = np.array([1, 4, 16, 64], dtype=np.int64)
        pred_beats = pred_times * 2.0

        rec_uncached = scoring.score_generated_chart(
            pred_times,
            pred_codes,
            gt_times,
            gt_codes,
            pred_beats=pred_beats,
            gt_beats=gt_beats,
        )
        gt_stats = scoring.precompute_gt_chart_stats(
            gt_times, gt_codes, gt_beats=gt_beats
        )
        rec_cached = scoring.score_generated_chart(
            pred_times,
            pred_codes,
            gt_times,
            gt_codes,
            pred_beats=pred_beats,
            gt_beats=gt_beats,
            gt_stats=gt_stats,
        )
        self.assertEqual(rec_uncached.keys(), rec_cached.keys())
        for k in rec_uncached:
            if isinstance(rec_uncached[k], np.ndarray):
                np.testing.assert_array_equal(rec_uncached[k], rec_cached[k])
            else:
                self.assertEqual(rec_uncached[k], rec_cached[k], k)

        # Verify gt_stats_cache_scope deduplicates GT stats across multiple calls.
        grid = beat_tracking.BeatGrid(
            beat_times=np.arange(0.0, 4.0, 0.5, dtype=np.float64),
            downbeat_times=np.array([0.0], dtype=np.float64),
            bpm=120.0,
            tracker="oracle",
        )
        chart = types.E2eChartGroundTruth(
            song_key="p/s",
            normalized_id="s",
            difficulty="challenge",
            meter=10,
            gt_times_sec=gt_times,
            gt_arrow_codes=gt_codes,
            n_gt_beats=8,
            target_density=1.0,
            gt_beats=gt_beats,
        )
        song = types.E2eSongGroup(
            song_key="p/s",
            normalized_id="s",
            audio_path="s.ogg",
            oracle_grid=grid,
            gt_bpm=120.0,
            charts=(chart,),
        )
        timings = {"scoring_s": 0.0, "mode_elapsed:e2e": 0.0}
        records: dict[str, list[dict[str, object]]] = {"e2e": []}
        counts: dict[str, dict[str, list[tuple[int, float, int]]]] = {
            "e2e": {"p/s": []}
        }
        with (
            mock.patch.object(
                scoring,
                "precompute_gt_chart_stats",
                wraps=scoring.precompute_gt_chart_stats,
                autospec=True,
            ) as spy_pre,
            scoring.gt_stats_cache_scope(),
        ):
            for seed_val in (1, 2, 3):
                superbatch.score_decoded_chart_batch(
                    [(song, "e2e", seed_val, chart, grid)],
                    [(pred_times, pred_codes)],
                    first_seed=1,
                    timings=timings,
                    records_by_mode=records,  # type: ignore[arg-type]
                    counts_by_mode=counts,
                )
        self.assertEqual(spy_pre.call_count, 1)

        # Verify streak helper matches reference loop on all-jump and random arrays.
        from stepcovnet.stage2 import constants as selection_constants

        self.assertEqual(scoring.max_same_panel_streak(np.array([5, 5, 5])), 0)
        rand_codes = rng.integers(0, 256, size=64, dtype=np.int64)
        digits = selection_constants.ARROW_TO_DIGITS[rand_codes]
        active = (digits == 1) | (digits == 2)
        counts_ref = np.sum(active, axis=-1)
        best_ref = cur_ref = 0
        prev_p: int | None = None
        for idx in range(rand_codes.size):
            if int(counts_ref[idx]) != 1:
                prev_p = None
                cur_ref = 0
                continue
            p_i = int(np.argmax(active[idx]))
            cur_ref = cur_ref + 1 if p_i == prev_p else 1
            prev_p = p_i
            best_ref = max(best_ref, cur_ref)
        self.assertEqual(scoring.max_same_panel_streak(rand_codes), best_ref)

    def test_gt_stats_cache_getter_and_readonly_hists(self) -> None:
        self.assertIsNone(scoring.get_active_gt_stats_cache())
        gt_times = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        gt_codes = np.array([1, 4, 5], dtype=np.int64)
        gt_stats = scoring.precompute_gt_chart_stats(gt_times, gt_codes)
        self.assertFalse(gt_stats.gt_arrow_hist.flags.writeable)
        self.assertFalse(gt_stats.gt_kind_hist.flags.writeable)
        rec = scoring.score_generated_chart(
            gt_times, gt_codes, gt_times, gt_codes, gt_stats=gt_stats
        )
        self.assertFalse(rec["gt_arrow_hist"].flags.writeable)
        self.assertFalse(rec["gt_kind_hist"].flags.writeable)
        with self.assertRaises(ValueError):
            rec["gt_arrow_hist"][0] = 99.0
        with scoring.gt_stats_cache_scope() as active:
            self.assertIs(scoring.get_active_gt_stats_cache(), active)
        self.assertIsNone(scoring.get_active_gt_stats_cache())

    def test_scoring_validation_unsorted_inputs_and_equal_monotonicity(self) -> None:
        with self.assertRaises(ValueError):
            scoring.precompute_gt_chart_stats(
                np.array([0.0, 0.5]), np.array([1]), gt_beats=None
            )
        unsorted_gt = scoring.precompute_gt_chart_stats(
            np.array([1.0, 0.5]), np.array([4, 1]), gt_beats=None
        )
        np.testing.assert_allclose(unsorted_gt.gt_times_sec, [0.5, 1.0])

        with self.assertRaises(ValueError):
            scoring.score_generated_chart(
                np.array([0.0, 0.5]),
                np.array([1]),
                np.array([0.0]),
                np.array([1]),
            )
        rec = scoring.score_generated_chart(
            np.array([1.0, 0.5]),
            np.array([4, 1]),
            np.array([0.5, 1.0]),
            np.array([1, 4]),
            pred_beats=np.array([2.0, 1.0]),
            gt_beats=np.array([1.0, 2.0]),
        )
        self.assertAlmostEqual(rec["ev_f1_20ms"], 1.0)
        rec_no_beats = scoring.score_generated_chart(
            np.array([1.0, 0.5]),
            np.array([4, 1]),
            np.array([0.5, 1.0]),
            np.array([1, 4]),
            pred_beats=None,
            gt_beats=None,
        )
        self.assertAlmostEqual(rec_no_beats["ev_f1_20ms"], 1.0)

        mono_eq = scoring.compute_pack_monotonicity(
            {"pack/s": [(10, 2.0, 40), (10, 2.0, 35)]}
        )
        self.assertEqual(mono_eq["n_pairs"], 0)
        self.assertEqual(mono_eq["pack_monotonicity_rate"], 1.0)
