import unittest

import numpy as np

from stepcovnet.core import timing_match


class TimingMatchTest(unittest.TestCase):
    def test_timing_match_counts_exact_and_short(self) -> None:
        tol = 0.02
        pred = np.array([0.0, 0.05, 0.10], dtype=np.float64)
        ref = np.array([0.0, 0.04, 0.10], dtype=np.float64)
        self.assertEqual(
            timing_match.timing_match_counts_numpy(pred, ref, tolerance_sec=tol),
            (3, 3),
        )
        self.assertEqual(
            timing_match.timing_match_counts_numpy(
                pred[:2],
                ref,
                tolerance_sec=tol,
            ),
            (2, 3),
        )

    def test_timing_match_rate_penalizes_extra_predictions(self) -> None:
        tol = 0.02
        pred = np.array([0.0, 0.04, 0.10, 0.20], dtype=np.float64)
        ref = np.array([0.0, 0.04, 0.10], dtype=np.float64)
        self.assertAlmostEqual(
            timing_match.timing_match_rate_numpy(pred, ref, tolerance_sec=tol),
            3.0 / 4.0,
        )

    def test_timing_match_rate_missing_predictions(self) -> None:
        tol = 0.02
        pred = np.array([0.0, 0.04], dtype=np.float64)
        ref = np.array([0.0, 0.04, 0.10], dtype=np.float64)
        self.assertAlmostEqual(
            timing_match.timing_match_rate_numpy(pred, ref, tolerance_sec=tol),
            2.0 / 3.0,
        )

    def test_timing_match_rate_empty_ref(self) -> None:
        self.assertEqual(
            timing_match.timing_match_rate_numpy(
                np.array([1.0]),
                np.array([]),
                tolerance_sec=0.02,
            ),
            0.0,
        )

    def test_reference_times_from_mask_sorts_and_filters(self) -> None:
        times = np.array([0.5, 0.1, 0.3, 0.0], dtype=np.float32)
        mask = np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float32)
        kept = timing_match.reference_times_from_mask(times, mask)
        np.testing.assert_allclose(kept, [0.0, 0.3, 0.5])

    def test_timing_match_report_fields(self) -> None:
        report = timing_match.timing_match_report(
            np.array([0.0, 0.02]),
            np.array([0.0, 0.05]),
            tolerance_sec=0.02,
        )
        self.assertEqual(report["n_matched"], 1)
        self.assertEqual(report["n_pred"], 2)
        self.assertEqual(report["n_ref"], 2)
        self.assertEqual(report["n_denom"], 2)
        self.assertAlmostEqual(report["rate"], 0.5)
        self.assertAlmostEqual(report["tolerance_sec"], 0.02)

    def test_micro_timing_match_rate(self) -> None:
        self.assertAlmostEqual(
            timing_match.micro_timing_match_rate(633.0, 634.0, 634.0),
            633.0 / 634.0,
        )
        self.assertAlmostEqual(
            timing_match.micro_timing_match_rate(634.0, 634.0, 635.0),
            634.0 / 635.0,
        )
        self.assertEqual(
            timing_match.micro_timing_match_rate(0.0, 0.0, 0.0),
            0.0,
        )

    def test_ordered_aliases_match_canonical(self) -> None:
        pred = np.array([1.0, 2.0])
        ref = np.array([1.01, 2.0])
        self.assertEqual(
            timing_match.ordered_onset_match_counts_numpy(
                pred,
                ref,
                tolerance_sec=0.02,
            ),
            timing_match.timing_match_counts_numpy(
                pred,
                ref,
                tolerance_sec=0.02,
            ),
        )

    def test_wrappers_and_empty_branches(self) -> None:
        self.assertEqual(
            timing_match.reference_times_from_mask(
                np.array([1.0, 2.0]), np.array([0.0, 0.0])
            ).size,
            0,
        )
        self.assertEqual(
            timing_match.timing_match_counts_numpy(
                np.array([]), np.array([1.0, 2.0]), tolerance_sec=0.02
            ),
            (0, 2),
        )
        self.assertEqual(timing_match.timing_match_rate_from_counts(0, 0, 0), 0.0)

        tol = np.array([0.02], dtype=np.float64)
        pred = np.array([0.0, 1.0, 2.0], dtype=np.float64)
        ref = np.array([0.01, 1.5, 2.0], dtype=np.float64)
        m, r, p = timing_match.timing_match_wrapper(pred, ref, tol)
        self.assertEqual((float(m), float(r), float(p)), (2.0, 3.0, 3.0))

        mask = np.array([1.0, 0.0, 1.0], dtype=np.float32)
        mt, rt, pt = timing_match.timing_match_teacher_wrapper(pred, ref, mask, tol)
        self.assertEqual((float(mt), float(rt), float(pt)), (2.0, 2.0, 2.0))


if __name__ == "__main__":
    unittest.main()
