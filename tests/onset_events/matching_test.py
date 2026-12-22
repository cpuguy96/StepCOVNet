import unittest

import numpy as np

from stepcovnet.onset_events import matching


class MatchingTest(unittest.TestCase):
    def test_default_tolerance_constant(self):
        self.assertEqual(matching.DEFAULT_TOLERANCE_SEC, 0.02)

    def test_perfect_one_to_one_match(self):
        pred_times = np.array([0.5, 1.0, 2.0], dtype=np.float32)
        gt_times = np.array([0.51, 1.01, 2.0, 0.0], dtype=np.float32)
        gt_mask = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float32)

        result = matching.match_onsets_numpy(pred_times, gt_times, gt_mask)

        self.assertEqual(int(result.num_matches[0]), 3)
        np.testing.assert_array_equal(result.matched_pred_indices[0, :3], [0, 1, 2])
        np.testing.assert_array_equal(result.matched_gt_indices[0, :3], [0, 1, 2])
        self.assertFalse(result.pred_unmatched_mask.any())
        self.assertFalse(result.gt_unmatched_mask[0, :3].any())
        self.assertFalse(result.gt_unmatched_mask[0, 3])

    def test_no_valid_gt_onsets(self):
        pred_times = np.array([0.5, 1.0], dtype=np.float32)
        gt_times = np.zeros(4, dtype=np.float32)
        gt_mask = np.zeros(4, dtype=np.float32)

        result = matching.match_onsets_numpy(pred_times, gt_times, gt_mask)

        self.assertEqual(int(result.num_matches[0]), 0)
        np.testing.assert_array_equal(result.matched_pred_indices[0], [-1, -1])
        self.assertTrue(result.pred_unmatched_mask.all())
        self.assertFalse(result.gt_unmatched_mask.any())

    def test_no_pred_within_tolerance(self):
        pred_times = np.array([0.0, 0.5, 1.0], dtype=np.float32)
        gt_times = np.array([2.0, 3.0], dtype=np.float32)
        gt_mask = np.array([1.0, 1.0], dtype=np.float32)

        result = matching.match_onsets_numpy(pred_times, gt_times, gt_mask)

        self.assertEqual(int(result.num_matches[0]), 0)
        self.assertTrue(result.pred_unmatched_mask.all())
        self.assertTrue(result.gt_unmatched_mask[0, :2].all())

    def test_tolerance_boundary(self):
        pred_times = np.array([0.0, 0.02], dtype=np.float32)
        gt_times = np.array([0.02, 0.05], dtype=np.float32)
        gt_mask = np.array([1.0, 1.0], dtype=np.float32)

        result = matching.match_onsets_numpy(
            pred_times, gt_times, gt_mask, tolerance_sec=0.02
        )

        self.assertEqual(int(result.num_matches[0]), 1)
        self.assertEqual(int(result.matched_pred_indices[0, 0]), 1)
        self.assertEqual(int(result.matched_gt_indices[0, 0]), 0)
        self.assertTrue(result.pred_unmatched_mask[0, 0])
        self.assertTrue(result.gt_unmatched_mask[0, 1])

    def test_more_predictions_than_gt(self):
        pred_times = np.array([1.0, 1.01, 1.02, 5.0], dtype=np.float32)
        gt_times = np.array([1.005, 0.0], dtype=np.float32)
        gt_mask = np.array([1.0, 0.0], dtype=np.float32)

        result = matching.match_onsets_numpy(pred_times, gt_times, gt_mask)

        self.assertEqual(int(result.num_matches[0]), 1)
        self.assertEqual(int(result.matched_gt_indices[0, 0]), 0)
        self.assertEqual(int(np.sum(~result.pred_unmatched_mask[0])), 1)
        self.assertFalse(result.gt_unmatched_mask[0, 0])

    def test_more_gt_than_predictions(self):
        pred_times = np.array([1.0, 3.0], dtype=np.float32)
        gt_times = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        gt_mask = np.array([1.0, 1.0, 1.0], dtype=np.float32)

        result = matching.match_onsets_numpy(pred_times, gt_times, gt_mask)

        self.assertEqual(int(result.num_matches[0]), 2)
        self.assertTrue(result.gt_unmatched_mask[0, 1])
        self.assertFalse(result.gt_unmatched_mask[0, [0, 2]].any())

    def test_competing_predictions_pick_closest(self):
        pred_times = np.array([1.0, 1.005, 2.0], dtype=np.float32)
        gt_times = np.array([1.002, 2.0], dtype=np.float32)
        gt_mask = np.array([1.0, 1.0], dtype=np.float32)

        result = matching.match_onsets_numpy(pred_times, gt_times, gt_mask)

        self.assertEqual(int(result.num_matches[0]), 2)
        matched_preds = set(result.matched_pred_indices[0, :2].tolist())
        self.assertIn(0, matched_preds)
        self.assertIn(2, matched_preds)
        self.assertNotIn(1, matched_preds)

    def test_batch_dimension(self):
        pred_times = np.array(
            [[0.5, 1.0], [10.0, 11.0]],
            dtype=np.float32,
        )
        gt_times = np.array(
            [[0.51, 1.01, 0.0], [10.01, 11.01, 0.0]],
            dtype=np.float32,
        )
        gt_mask = np.array(
            [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
            dtype=np.float32,
        )

        result = matching.match_onsets_numpy(pred_times, gt_times, gt_mask)

        self.assertEqual(result.num_matches.shape, (2,))
        self.assertEqual(int(result.num_matches[0]), 2)
        self.assertEqual(int(result.num_matches[1]), 2)
        self.assertFalse(result.pred_unmatched_mask.any())

    def test_optional_pred_confidence_accepted(self):
        pred_times = np.array([1.0], dtype=np.float32)
        gt_times = np.array([1.0], dtype=np.float32)
        gt_mask = np.array([1.0], dtype=np.float32)
        pred_confidence = np.array([0.9], dtype=np.float32)

        result = matching.match_onsets_numpy(
            pred_times, gt_times, gt_mask, pred_confidence=pred_confidence
        )

        self.assertEqual(int(result.num_matches[0]), 1)

    def test_invalid_tolerance_raises(self):
        pred_times = np.array([1.0], dtype=np.float32)
        gt_times = np.array([1.0], dtype=np.float32)
        gt_mask = np.array([1.0], dtype=np.float32)

        with self.assertRaises(ValueError):
            matching.match_onsets_numpy(
                pred_times, gt_times, gt_mask, tolerance_sec=-0.01
            )

    def test_shape_mismatch_raises(self):
        pred_times = np.array([[1.0, 2.0]], dtype=np.float32)
        gt_times = np.array([[1.0]], dtype=np.float32)
        gt_mask = np.array([[1.0, 0.0]], dtype=np.float32)

        with self.assertRaises(ValueError):
            matching.match_onsets_numpy(pred_times, gt_times, gt_mask)

    def test_invalid_rank_raises(self):
        pred_times = np.array([[[1.0]]], dtype=np.float32)
        gt_times = np.array([[1.0]], dtype=np.float32)
        gt_mask = np.array([[1.0]], dtype=np.float32)

        with self.assertRaises(ValueError):
            matching.match_onsets_numpy(pred_times, gt_times, gt_mask)

    def test_assign_onset_pairs_ordered_pairs_by_sorted_gt_index(self):
        pred_times = np.array([9.0, 0.5], dtype=np.float64)
        gt_times = np.array([0.5, 3.0, 0.0], dtype=np.float64)
        gt_mask = np.array([1.0, 1.0, 0.0], dtype=np.float64)

        result = matching.assign_onset_pairs_ordered_numpy(
            pred_times, gt_times, gt_mask
        )

        self.assertEqual(int(result.num_matches[0]), 2)
        self.assertEqual(result.matched_pred_indices[0].tolist(), [0, 1])
        self.assertEqual(result.matched_gt_indices[0].tolist(), [0, 1])
        self.assertFalse(result.pred_unmatched_mask[0].any())

    def test_assign_onset_pairs_ordered_marks_extra_gt_unmatched(self):
        pred_times = np.array([0.5], dtype=np.float64)
        gt_times = np.array([0.5, 1.0], dtype=np.float64)
        gt_mask = np.array([1.0, 1.0], dtype=np.float64)

        result = matching.assign_onset_pairs_ordered_numpy(
            pred_times, gt_times, gt_mask
        )

        self.assertEqual(int(result.num_matches[0]), 1)
        self.assertTrue(result.gt_unmatched_mask[0, 1])

    def test_match_onsets_component_decomp_matches_dense_hungarian(self):
        import scipy.optimize

        rng = np.random.default_rng(123)
        for tol in (0.0, 0.02, 0.05):
            for _ in range(15):
                n_p = int(rng.integers(0, 60))
                n_g = int(rng.integers(0, 60))
                p = rng.uniform(0.0, 2.0, size=n_p)
                g = rng.uniform(0.0, 2.0, size=n_g)
                # Inject exact ties and boundary neighbors to stress components.
                if n_p >= 3 and n_g >= 3:
                    p[0] = g[0]
                    p[1] = g[1] + tol
                    p[2] = g[2] - tol * 0.5
                mask = (rng.random(n_g) > 0.15).astype(np.float64)
                res = matching.match_onsets_numpy(p, g, mask, tolerance_sec=tol)
                n_m = int(res.num_matches[0])
                p_idx = res.matched_pred_indices[0, :n_m]
                g_idx = res.matched_gt_indices[0, :n_m]
                cost_fast = (
                    float(np.sum(np.abs(p[p_idx] - g[g_idx]))) if n_m > 0 else 0.0
                )

                # Reference dense Hungarian matching.
                valid_g = np.flatnonzero(mask.astype(bool))
                if n_p == 0 or valid_g.size == 0:
                    self.assertEqual(n_m, 0)
                    continue
                diff = np.abs(p[:, None] - g[valid_g][None, :])
                cost_m = np.where(diff <= tol, diff, matching._LARGE_COST)
                rows, cols = scipy.optimize.linear_sum_assignment(cost_m)
                keep = diff[rows, cols] <= tol
                n_ref = int(np.sum(keep))
                cost_ref = float(np.sum(diff[rows[keep], cols[keep]]))
                self.assertEqual(n_m, n_ref)
                self.assertAlmostEqual(cost_fast, cost_ref, places=12)
                for pi, gi in zip(p_idx.tolist(), g_idx.tolist(), strict=True):
                    self.assertLessEqual(abs(float(p[pi]) - float(g[gi])), tol)
                    self.assertFalse(res.pred_unmatched_mask[0, pi])
                    self.assertFalse(res.gt_unmatched_mask[0, gi])
                self.assertEqual(int(np.sum(~res.pred_unmatched_mask[0])), n_m)
                self.assertEqual(int(np.sum(~res.gt_unmatched_mask[0, valid_g])), n_m)

    def test_match_onsets_nonfinite_falls_back_cleanly(self):
        pred_times = np.array([0.5, np.nan, 1.0], dtype=np.float64)
        gt_times = np.array([0.5, 1.0], dtype=np.float64)
        gt_mask = np.array([1.0, 1.0], dtype=np.float64)

        result = matching.match_onsets_numpy(pred_times, gt_times, gt_mask)

        self.assertEqual(int(result.num_matches[0]), 2)
        self.assertTrue(result.pred_unmatched_mask[0, 1])

    def test_match_onsets_nonfinite_with_unmatched_pred(self):
        pred_times = np.array([0.5, np.nan, 10.0], dtype=np.float64)
        gt_times = np.array([0.5, 1.0], dtype=np.float64)
        gt_mask = np.array([1.0, 1.0], dtype=np.float64)

        result = matching.match_onsets_numpy(pred_times, gt_times, gt_mask)

        self.assertEqual(int(result.num_matches[0]), 1)
        self.assertFalse(result.pred_unmatched_mask[0, 0])
        self.assertTrue(result.pred_unmatched_mask[0, 1])
        self.assertTrue(result.pred_unmatched_mask[0, 2])
        self.assertTrue(result.gt_unmatched_mask[0, 1])

    def test_match_onsets_split_tol_margin_rejects_out_of_tolerance_components(self):
        # Just beyond tol=0.02 but inside split_tol=tol*(1+1e-12)+1e-15.
        eps_outside = 0.02 + 1e-14
        res_multi_gt = matching.match_onsets_numpy(
            np.array([eps_outside], dtype=np.float64),
            np.array([0.0, 0.0], dtype=np.float64),
            np.array([1.0, 1.0], dtype=np.float64),
            tolerance_sec=0.02,
        )
        self.assertEqual(int(res_multi_gt.num_matches[0]), 0)
        self.assertTrue(res_multi_gt.pred_unmatched_mask[0, 0])
        self.assertTrue(res_multi_gt.gt_unmatched_mask[0].all())

        res_multi_pred = matching.match_onsets_numpy(
            np.array([eps_outside, eps_outside], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            np.array([1.0], dtype=np.float64),
            tolerance_sec=0.02,
        )
        self.assertEqual(int(res_multi_pred.num_matches[0]), 0)
        self.assertTrue(res_multi_pred.pred_unmatched_mask[0].all())
        self.assertTrue(res_multi_pred.gt_unmatched_mask[0, 0])

    def test_assign_onset_pairs_ordered_no_valid_gt(self):
        pred_times = np.array([0.5, 1.0], dtype=np.float64)
        gt_times = np.array([0.5, 1.0], dtype=np.float64)
        gt_mask = np.array([0.0, 0.0], dtype=np.float64)

        result = matching.assign_onset_pairs_ordered_numpy(
            pred_times, gt_times, gt_mask
        )

        self.assertEqual(int(result.num_matches[0]), 0)
        self.assertTrue(result.pred_unmatched_mask[0].all())
        self.assertFalse(result.gt_unmatched_mask[0].any())

    def test_assign_onset_pairs_l1_matches_and_handles_empty_gt(self):
        pred_times = np.array([[5.0, 1.0, 2.0], [0.5, 1.5, 2.5]], dtype=np.float64)
        gt_times = np.array([[2.1, 0.9, 99.0], [1.0, 2.0, 3.0]], dtype=np.float64)
        gt_mask = np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
        pred_conf = np.ones_like(pred_times)

        result = matching.assign_onset_pairs_l1_numpy(
            pred_times, gt_times, gt_mask, pred_confidence=pred_conf
        )

        self.assertEqual(result.num_matches.tolist(), [2, 0])
        self.assertEqual(result.matched_pred_indices[0, :2].tolist(), [1, 2])
        self.assertEqual(result.matched_gt_indices[0, :2].tolist(), [1, 0])
        self.assertTrue(result.pred_unmatched_mask[0, 0])
        self.assertFalse(result.gt_unmatched_mask[0].any())
        self.assertTrue(result.pred_unmatched_mask[1].all())
        self.assertFalse(result.gt_unmatched_mask[1].any())


if __name__ == "__main__":
    unittest.main()
