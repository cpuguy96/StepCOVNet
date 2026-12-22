import unittest

from stepcovnet.slot48 import metric_names as mn


class OnsetMetricNamesTest(unittest.TestCase):
    def test_resolve_checkpoint_legacy_gate(self) -> None:
        self.assertEqual(
            mn.resolve_checkpoint_metric("val_overfit_gate"),
            "val_overfit_gate",
        )

    def test_resolve_checkpoint_canonical_gate(self) -> None:
        self.assertEqual(
            mn.resolve_checkpoint_metric("val_gate_teacher"),
            "val_overfit_gate",
        )

    def test_resolve_checkpoint_pointer_loss(self) -> None:
        self.assertEqual(
            mn.resolve_checkpoint_metric("val_pointer_loss"),
            "val_pointer_loss",
        )
        # AR trainer uses min mode when "loss" is in the monitor name.
        self.assertIn("loss", mn.resolve_checkpoint_metric("val_pointer_loss"))

    def test_publish_legacy_val_aliases(self) -> None:
        logs = {"val_timing_match_teacher": 0.99, "val_aux_f1_hungarian": 0.98}
        mn.publish_legacy_val_aliases(logs)
        self.assertEqual(logs["val_ordered_onset_match"], 0.99)
        self.assertEqual(logs["val_event_onset_f1"], 0.98)

    def test_publish_legacy_from_legacy_keys(self) -> None:
        logs = {"val_ordered_onset_match": 1.0}
        mn.publish_legacy_val_aliases(logs)
        self.assertEqual(logs["val_timing_match_teacher"], 1.0)

    def test_canonical_name_and_tier_lookup(self) -> None:
        self.assertEqual(mn.canonical_metric_name("overfit_gate"), mn.GATE_TEACHER)
        self.assertEqual(mn.canonical_metric_name("custom_metric"), "custom_metric")
        self.assertEqual(mn.tier_for_eval_key("timing_match"), "primary")
        self.assertEqual(mn.tier_for_eval_key("event_f1"), "aux")
        self.assertEqual(mn.tier_for_eval_key("unknown_field"), "diag")


if __name__ == "__main__":
    unittest.main()
