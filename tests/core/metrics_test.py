import unittest

import numpy as np

from stepcovnet.core import metrics


def _one_hot_pred(batch_size, seq_len, num_classes, class_indices):
    """Build y_pred so argmax gives class_indices. class_indices shape (batch, seq)."""
    y = np.zeros((batch_size, seq_len, num_classes), dtype=np.float32)
    for b in range(batch_size):
        for s in range(seq_len):
            y[b, s, class_indices[b, s]] = 1.0
    return y


class ArrowDistributionMatchMetricTest(unittest.TestCase):
    def setUp(self):
        self.metric = metrics.ArrowDistributionMatchMetric(
            num_classes=4, ignore_class=0, name="arrow_dist_match"
        )

    def test_perfect_match_returns_one(self):
        # Predictions exactly match labels -> same distribution -> JSD=0 -> result=1
        y_true = np.array([[1, 2, 3]], dtype=np.int32)
        y_pred = _one_hot_pred(1, 3, 4, np.array([[1, 2, 3]]))
        self.metric.update_state(y_true, y_pred)
        result = self.metric.result()
        self.assertAlmostEqual(float(result), 1.0, places=5)

    def test_total_mismatch_returns_low(self):
        # All true are class 1, all pred are class 2 -> distributions differ
        y_true = np.array([[1, 1, 1]], dtype=np.int32)
        y_pred = _one_hot_pred(1, 3, 4, np.array([[2, 2, 2]]))
        self.metric.update_state(y_true, y_pred)
        result = self.metric.result()
        self.assertLess(float(result), 0.5)
        self.assertGreaterEqual(float(result), 0.0)

    def test_ignore_class_zero_excludes_padding(self):
        # Positions with y_true=0 are not counted; pred matches true on non-padding
        y_true = np.array([[0, 1, 0, 2]], dtype=np.int32)
        class_indices = np.array([[0, 1, 0, 2]])  # pred at 0,2 are ignored
        y_pred = _one_hot_pred(1, 4, 4, class_indices)
        self.metric.update_state(y_true, y_pred)
        result = self.metric.result()
        self.assertAlmostEqual(float(result), 1.0, places=5)

    def test_reset_state_clears_accumulation(self):
        y_true = np.array([[1, 2]], dtype=np.int32)
        y_pred = _one_hot_pred(1, 2, 4, np.array([[1, 2]]))
        self.metric.update_state(y_true, y_pred)
        self.metric.reset_state()
        # After reset, update with same data again; result should be 1.0 (not 2x counts)
        self.metric.update_state(y_true, y_pred)
        result = self.metric.result()
        self.assertAlmostEqual(float(result), 1.0, places=5)

    def test_get_config(self):
        m = metrics.ArrowDistributionMatchMetric(
            num_classes=8, ignore_class=0, name="custom_name"
        )
        config = m.get_config()
        self.assertEqual(config["num_classes"], 8)
        self.assertEqual(config["ignore_class"], 0)
        self.assertEqual(config["name"], "custom_name")

    def test_batch_and_sequence_aggregation(self):
        # Multiple batch items and steps; pred matches true -> result 1
        y_true = np.array([[1, 2], [3, 1]], dtype=np.int32)
        y_pred = _one_hot_pred(2, 2, 4, np.array([[1, 2], [3, 1]]))
        self.metric.update_state(y_true, y_pred)
        result = self.metric.result()
        self.assertAlmostEqual(float(result), 1.0, places=5)

    def test_default_256_classes_accepts_arrow_shapes(self):
        # Smoke test: metric with default num_classes=256 and (1, 10, 256) pred
        metric_256 = metrics.ArrowDistributionMatchMetric()
        y_true = np.ones((1, 10), dtype=np.int32)  # all class 1
        y_pred = np.zeros((1, 10, 256), dtype=np.float32)
        y_pred[:, :, 1] = 1.0
        metric_256.update_state(y_true, y_pred)
        result = metric_256.result()
        self.assertAlmostEqual(float(result), 1.0, places=5)

    def test_torch_tensor_argmax_avoids_full_float_logits_copy(self):
        import torch

        y_true = torch.tensor([[1, 2, 3]], dtype=torch.long)
        y_pred = torch.zeros((1, 3, 256), dtype=torch.bfloat16)
        y_pred[0, 0, 1] = 5.0
        y_pred[0, 1, 2] = 5.0
        y_pred[0, 2, 3] = 5.0

        class _NoFloatLogitsTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, data):
                return torch.Tensor._make_subclass(cls, data)

            def to(self, *args, **kwargs):
                if kwargs.get("dtype") == torch.float32 or (
                    args and args[0] == torch.float32
                ):
                    raise AssertionError(
                        "Should take argmax before converting logits to float32"
                    )
                return super().to(*args, **kwargs)

        metric_256 = metrics.ArrowDistributionMatchMetric()
        metric_256.update_state(y_true, _NoFloatLogitsTensor(y_pred))
        self.assertAlmostEqual(float(metric_256.result()), 1.0, places=5)

    def test_torch_non_long_y_true_and_all_padding(self):
        import torch

        metric_256 = metrics.ArrowDistributionMatchMetric()
        y_true_i32 = torch.tensor([[1, 2, 0]], dtype=torch.int32)
        y_pred = _one_hot_pred(1, 3, 256, np.array([[1, 2, 0]]))
        metric_256.update_state(y_true_i32, y_pred)
        self.assertAlmostEqual(float(metric_256.result()), 1.0, places=5)

        metric_pad = metrics.ArrowDistributionMatchMetric()
        metric_pad.update_state(torch.zeros((1, 2), dtype=torch.long), y_pred[:, :2, :])
        self.assertEqual(float(np.sum(metric_pad.true_counts)), 0.0)


class ArrowNoteKindDistributionMetricTest(unittest.TestCase):
    """Arrow codes: 0=empty, 1=0001 single, 5=0011 chord, 2=0002 hold_start, 3=0003 hold_end, 11=0023 hold_both."""

    def setUp(self):
        self.metric = metrics.ArrowNoteKindDistributionMetric(
            num_note_kinds=6, ignore_class=0, name="arrow_note_kind_dist_match"
        )

    def test_perfect_match_returns_one(self):
        y_true = np.array([[1, 5, 2]], dtype=np.int32)  # single, chord, hold_start
        y_pred = _one_hot_pred(1, 3, 256, np.array([[1, 5, 2]]))
        self.metric.update_state(y_true, y_pred)
        result = self.metric.result()
        self.assertAlmostEqual(float(result), 1.0, places=5)

    def test_mismatch_returns_lower(self):
        y_true = np.array([[1, 1, 1]], dtype=np.int32)  # all single
        y_pred = _one_hot_pred(1, 3, 256, np.array([[5, 5, 5]]))  # all chord
        self.metric.update_state(y_true, y_pred)
        result = self.metric.result()
        self.assertLess(float(result), 1.0)
        self.assertGreaterEqual(float(result), 0.0)

    def test_ignore_class_zero_excludes_padding(self):
        y_true = np.array([[0, 1, 0, 2]], dtype=np.int32)
        y_pred = _one_hot_pred(1, 4, 256, np.array([[0, 1, 0, 2]]))
        self.metric.update_state(y_true, y_pred)
        result = self.metric.result()
        self.assertAlmostEqual(float(result), 1.0, places=5)

    def test_reset_state(self):
        y_true = np.array([[1, 2]], dtype=np.int32)
        y_pred = _one_hot_pred(1, 2, 256, np.array([[1, 2]]))
        self.metric.update_state(y_true, y_pred)
        self.metric.reset_state()
        self.metric.update_state(y_true, y_pred)
        result = self.metric.result()
        self.assertAlmostEqual(float(result), 1.0, places=5)

    def test_get_config(self):
        m = metrics.ArrowNoteKindDistributionMetric(
            num_note_kinds=6, ignore_class=0, name="custom"
        )
        config = m.get_config()
        self.assertEqual(config["num_note_kinds"], 6)
        self.assertEqual(config["ignore_class"], 0)
        self.assertEqual(config["name"], "custom")


class ComputeChartValidityViolationsTest(unittest.TestCase):
    """Tests for compute_chart_validity_violations (numpy helper used by check script)."""

    def test_valid_hold_sequence_zero_violations(self):
        # 2 then 3 in column 0 -> valid
        codes = np.array([2, 3], dtype=np.int32)
        violations, hold_ends, examples = metrics.compute_chart_validity_violations(
            codes
        )
        self.assertEqual(violations, 0)
        self.assertEqual(hold_ends, 1)
        self.assertEqual(examples, [])

    def test_unmatched_hold_end_violation(self):
        # 3 with no preceding 2
        codes = np.array([3, 1], dtype=np.int32)
        violations, hold_ends, examples = metrics.compute_chart_validity_violations(
            codes
        )
        self.assertGreater(violations, 0)
        self.assertEqual(hold_ends, 1)
        # Code 3 = "0003" -> digit 3 in column 3
        self.assertIn((0, 3, "unmatched_3"), examples)

    def test_hold_end_after_tap_violation(self):
        # 1 then 3 in same column: 3 has no preceding 2 (orphan / unmatched_3)
        codes = np.array([1, 3], dtype=np.int32)
        violations, hold_ends, examples = metrics.compute_chart_validity_violations(
            codes
        )
        self.assertGreater(violations, 0)
        self.assertEqual(hold_ends, 1)
        # Code 1 = "0001", code 3 = "0003" -> column 3 has 1 then 3 -> unmatched_3
        self.assertIn((1, 3, "unmatched_3"), examples)

    def test_no_hold_ends_zero_hold_ends(self):
        codes = np.array([1, 1, 0], dtype=np.int32)
        violations, hold_ends, examples = metrics.compute_chart_validity_violations(
            codes
        )
        self.assertEqual(violations, 0)
        self.assertEqual(hold_ends, 0)
        self.assertEqual(examples, [])

    def test_both_rules_violated_single_hold_end_counted_once(self):
        # 1 then 3 in same column: one violation (unmatched_3; 3 has no preceding 2).
        codes = np.array([1, 3], dtype=np.int32)
        violations, hold_ends, examples = metrics.compute_chart_validity_violations(
            codes
        )
        self.assertEqual(hold_ends, 1)
        self.assertEqual(violations, 1)
        self.assertLessEqual(violations, hold_ends)

    def test_tap_during_hold_violation(self):
        # 2, 1, 3 in column 0: tap (1) while in HOLDING. Codes 128, 64, 192 = col0 digits 2,1,3.
        codes = np.array([128, 64, 192], dtype=np.int32)
        violations, hold_ends, examples = metrics.compute_chart_validity_violations(
            codes
        )
        self.assertGreater(violations, 0)
        self.assertEqual(hold_ends, 1)
        self.assertIn((1, 0, "tap_during_hold"), examples)

    def test_nested_hold_violation(self):
        # 2, 2, 3 in column 0: second 2 is nested. Codes 128, 128, 192.
        codes = np.array([128, 128, 192], dtype=np.int32)
        violations, hold_ends, examples = metrics.compute_chart_validity_violations(
            codes
        )
        self.assertGreater(violations, 0)
        self.assertEqual(hold_ends, 1)
        self.assertIn((1, 0, "nested_hold"), examples)

    def test_unterminated_hold_violation(self):
        # Single 2 (hold start) with no 3 in column 0. Code 128.
        codes = np.array([128], dtype=np.int32)
        violations, hold_ends, examples = metrics.compute_chart_validity_violations(
            codes
        )
        self.assertEqual(violations, 1)
        self.assertEqual(hold_ends, 0)
        self.assertIn((0, 0, "unterminated_hold"), examples)

    def test_vectorized_validity_exact_parity_with_reference(self):
        def _ref(
            arrow_codes: np.ndarray, max_examples: int = 5
        ) -> tuple[int, int, list[tuple[int, int, str]]]:
            codes = np.asarray(arrow_codes, dtype=np.int32).ravel()
            seq_len = len(codes)
            digits = np.zeros((seq_len, 4), dtype=np.int32)
            for i in range(seq_len):
                n = int(np.clip(codes[i], 0, 255))
                digits[i, 0] = (n // 64) % 4
                digits[i, 1] = (n // 16) % 4
                digits[i, 2] = (n // 4) % 4
                digits[i, 3] = n % 4
            violations = 0
            hold_ends = 0
            examples: list[tuple[int, int, str]] = []
            for c in range(4):
                run = 0
                for i in range(seq_len):
                    d = digits[i, c]
                    if d == 2:
                        if run >= 1:
                            violations += 1
                            if len(examples) < max_examples:
                                examples.append((i, c, "nested_hold"))
                        run += 1
                    elif d == 3:
                        hold_ends += 1
                        if run < 1:
                            violations += 1
                            if len(examples) < max_examples:
                                examples.append((i, c, "unmatched_3"))
                        else:
                            run -= 1
                    elif d == 1 and run >= 1:
                        violations += 1
                        if len(examples) < max_examples:
                            examples.append((i, c, "tap_during_hold"))
                if run > 0:
                    violations += 1
                    if len(examples) < max_examples:
                        examples.append((seq_len - 1, c, "unterminated_hold"))
            return int(violations), int(hold_ends), examples

        self.assertEqual(
            metrics.compute_chart_validity_violations(np.array([], dtype=np.int32)),
            (0, 0, []),
        )
        rng = np.random.default_rng(7)
        for _ in range(25):
            codes = rng.integers(
                -10, 270, size=int(rng.integers(1, 200)), dtype=np.int32
            )
            self.assertEqual(
                metrics.compute_chart_validity_violations(codes, max_examples=5),
                _ref(codes, max_examples=5),
            )


if __name__ == "__main__":
    unittest.main()
