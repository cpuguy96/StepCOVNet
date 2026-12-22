from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.stage2 import constants, hold_state


class HoldStateLutTest(unittest.TestCase):
    def test_hold_bits_tables_match_scalar_helpers(self) -> None:
        valid_lut = hold_state.valid_action_mask_table()
        vec_lut = hold_state.hold_bits_vec_table()
        next_lut = hold_state.hold_bits_next_table()

        self.assertEqual(valid_lut.shape, (16, 2, 2, constants.N_ARROW_CLASSES))
        self.assertEqual(vec_lut.shape, (16, constants.N_PANELS))
        self.assertEqual(next_lut.shape, (16, constants.N_ARROW_CLASSES))
        self.assertFalse(valid_lut.flags.writeable)
        self.assertFalse(vec_lut.flags.writeable)
        self.assertFalse(next_lut.flags.writeable)

        for bits in range(16):
            holding = np.array(
                [float((bits >> c) & 1) for c in range(constants.N_PANELS)],
                dtype=np.float32,
            )
            np.testing.assert_array_equal(vec_lut[bits], holding)
            for is_last in (False, True):
                for allow_empty in (False, True):
                    ref_mask = hold_state.valid_action_mask(
                        holding, is_last_step=is_last, allow_empty=allow_empty
                    )
                    np.testing.assert_array_equal(
                        valid_lut[bits, int(is_last), int(allow_empty)], ref_mask
                    )
            for code in (0, 1, 4, 16, 64, 65, 128, 130, 192, 195):
                nxt_holding = hold_state.update_hold_state(holding, code)
                nxt_bits = int(next_lut[bits, code])
                np.testing.assert_array_equal(vec_lut[nxt_bits], nxt_holding)

    def test_mirror_validation_ergonomics_and_foot_stance_edges(self) -> None:
        with self.assertRaises(ValueError):
            hold_state.mirror_panel_features(np.zeros((2, 4), dtype=np.float32), 9)
        with self.assertRaises(ValueError):
            hold_state.mirror_class_distribution(np.zeros((256,), dtype=np.float32), 9)
        with self.assertRaises(ValueError):
            hold_state.mirror_class_distribution(np.zeros((4,), dtype=np.float32), 1)
        with self.assertRaises(ValueError):
            hold_state.mirror_foot_stance_features(np.zeros((15,), dtype=np.float32), 9)

        empty_erg = hold_state.compute_sequence_ergonomics(np.array([], dtype=np.int64))
        self.assertEqual(empty_erg["n_steps"], 0.0)
        self.assertEqual(empty_erg["hard_validity"], 1.0)

        one_erg = hold_state.compute_sequence_ergonomics(np.array([1], dtype=np.int64))
        self.assertEqual(one_erg["same_panel_repeat_rate"], 0.0)
        self.assertEqual(one_erg["fast_jack_rate"], 0.0)

        rep_erg = hold_state.compute_sequence_ergonomics(
            np.array([1, 1], dtype=np.int64)
        )
        self.assertEqual(rep_erg["same_panel_repeat_rate"], 1.0)
        self.assertEqual(rep_erg["fast_jack_rate"], 1.0)

        zero_erg = hold_state.compute_sequence_ergonomics(
            np.array([0, 0], dtype=np.int64)
        )
        self.assertEqual(zero_erg["panel_entropy"], 0.0)

        # Center-panel repeat with times_sec only exercises time-based fast jack check.
        stance = hold_state.compute_causal_foot_stance(
            np.array([1, 4, 4, 4], dtype=np.int64),
            beats=None,
            times_sec=np.array([0.0, 0.1, 0.2, 0.7], dtype=np.float64),
        )
        self.assertEqual(stance.shape, (4, constants.FOOT_STANCE_DIM))

        # Out-of-range arrow code preserves stance while advancing step counters.
        s0 = hold_state.FootStanceState(steps_since_jump=1, steps_since_hold_end=2)
        s1 = hold_state.update_foot_stance_state(s0, 999)
        self.assertEqual(s1.steps_since_jump, 2)
        self.assertEqual(s1.steps_since_hold_end, 3)


if __name__ == "__main__":
    unittest.main()
