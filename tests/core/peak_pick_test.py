from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.core import peak_pick


class DdcPeakPickTest(unittest.TestCase):
    def test_hamming_width_must_be_odd(self):
        with self.assertRaises(ValueError):
            peak_pick.hamming_smooth(np.ones(8), width=4)

    def test_find_peaks_on_impulse(self):
        salience = np.zeros(21, dtype=np.float64)
        salience[10] = 1.0
        peaks = peak_pick.find_salience_peaks(salience, threshold=0.5)
        self.assertEqual(list(peaks), [10])
        empty = peak_pick.find_salience_peaks(np.zeros(0), threshold=0.5)
        self.assertEqual(empty.size, 0)

    def test_match_onsets_within_20ms(self):
        pred = np.array([1.000, 2.000], dtype=np.float32)
        gt = np.array([1.015, 2.050], dtype=np.float32)
        counts = peak_pick.match_onsets(pred, gt, tolerance_sec=0.02)
        self.assertEqual(counts.true_positives, 1)
        self.assertEqual(counts.false_positives, 1)
        self.assertEqual(counts.false_negatives, 1)
        self.assertGreater(counts.f_score, 0.0)

    def test_match_empty_and_negative_tolerance(self):
        self.assertEqual(
            peak_pick.match_onsets(np.zeros(0), np.array([1.0])).false_negatives,
            1,
        )
        self.assertEqual(
            peak_pick.match_onsets(np.array([1.0]), np.zeros(0)).false_positives,
            1,
        )
        with self.assertRaises(ValueError):
            peak_pick.match_onsets(np.array([0.0]), np.array([0.0]), tolerance_sec=-0.1)

    def test_f_score_c_and_micro(self):
        left = peak_pick.OnsetMatchCounts(1, 0, 0)
        right = peak_pick.OnsetMatchCounts(0, 1, 1)
        pooled = peak_pick.add_counts(left, right)
        self.assertAlmostEqual(peak_pick.f_score_c([1.0, 0.0]), 0.5)
        self.assertEqual(peak_pick.f_score_c([]), 0.0)
        self.assertEqual(pooled.true_positives, 1)
        self.assertGreater(peak_pick.f_score_m(pooled), 0.0)
        self.assertEqual(peak_pick.OnsetMatchCounts(0, 0, 0).precision, 0.0)
        self.assertEqual(peak_pick.OnsetMatchCounts(0, 0, 0).recall, 0.0)
        self.assertEqual(peak_pick.OnsetMatchCounts(0, 0, 0).f_score, 0.0)

    def test_peak_times_sec(self):
        salience = np.zeros(10, dtype=np.float64)
        salience[5] = 1.0
        times = peak_pick.peak_times_sec(salience, threshold=0.2)
        self.assertAlmostEqual(float(times[0]), 0.05, places=5)

    def test_peak_times_sec_preserves_float64_precision_past_16s(self):
        # Frame 10002 -> 100.02s; float32 casts 100.02 to 100.02000427 > 100.02,
        # which breaks exact 20 ms tolerance matching against gt=100.00s.
        salience = np.zeros(10005, dtype=np.float64)
        salience[10002] = 1.0
        times = peak_pick.peak_times_sec(salience, threshold=0.5)
        self.assertEqual(times.dtype, np.float64)
        counts = peak_pick.match_onsets(
            times, np.array([100.0], dtype=np.float64), tolerance_sec=0.02
        )
        self.assertEqual(counts.true_positives, 1)
        self.assertEqual(counts.false_positives, 0)
        self.assertEqual(counts.false_negatives, 0)

    def test_find_salience_peaks_plateau_dedupe_opt_in(self):
        # Flat plateau of 6 ones: Hamming(5) produces identical maxima at indices 4 and 5.
        salience = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
        legacy_peaks = peak_pick.find_salience_peaks(salience, threshold=0.5)
        self.assertEqual(list(legacy_peaks), [4, 5])

        deduped_peaks = peak_pick.find_salience_peaks(
            salience, threshold=0.5, dedupe_plateaus=True
        )
        self.assertEqual(len(deduped_peaks), 1)
        self.assertIn(int(deduped_peaks[0]), (4, 5))

        times = peak_pick.peak_times_sec(salience, threshold=0.5, dedupe_plateaus=True)
        self.assertEqual(times.size, 1)
        self.assertEqual(times.dtype, np.float64)

    def test_match_onsets_optimal_opt_in_and_default_unchanged(self):
        pred = np.array([0.095, 0.115], dtype=np.float64)
        gt = np.array([0.08, 0.10], dtype=np.float64)

        # Default greedy mode preserves exact legacy behavior (0.095 steals 0.10).
        greedy = peak_pick.match_onsets(pred, gt, tolerance_sec=0.02)
        self.assertEqual(
            (greedy.true_positives, greedy.false_positives, greedy.false_negatives),
            (1, 1, 1),
        )

        # Optimal two-pointer matching finds both valid pairs.
        opt = peak_pick.match_onsets(pred, gt, tolerance_sec=0.02, optimal=True)
        self.assertEqual(
            (opt.true_positives, opt.false_positives, opt.false_negatives), (2, 0, 0)
        )

    def test_plateau_dedupe_single_and_separated_and_optimal_edges(self):
        # Single peak and separated equal-height peaks exercise _collapse_plateau_peaks branches.
        single = np.zeros(9, dtype=np.float64)
        single[4] = 1.0
        self.assertEqual(
            list(
                peak_pick.find_salience_peaks(
                    single, threshold=0.5, dedupe_plateaus=True
                )
            ),
            [4],
        )
        two_sep = np.zeros(15, dtype=np.float64)
        two_sep[3] = 1.0
        two_sep[11] = 1.0
        self.assertEqual(
            list(
                peak_pick.find_salience_peaks(
                    two_sep, threshold=0.5, dedupe_plateaus=True
                )
            ),
            [3, 11],
        )
        # Optimal matching handles non-finite values and unmatched early/late entries.
        pred = np.array([0.1, 1.0, float("nan")], dtype=np.float64)
        gt = np.array([0.0, 0.5, float("inf")], dtype=np.float64)
        counts = peak_pick.match_onsets(pred, gt, tolerance_sec=0.02, optimal=True)
        self.assertEqual(counts.true_positives, 0)
        # Pred non-finite alone reaches the `not np.isfinite(p)` skip branch.
        counts_nan = peak_pick.match_onsets(
            np.array([float("nan")], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            tolerance_sec=0.02,
            optimal=True,
        )
        self.assertEqual(counts_nan.true_positives, 0)


if __name__ == "__main__":
    unittest.main()
