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
            self.assertEqual(hold_state.holding_to_bits(holding), bits)
            np.testing.assert_array_equal(vec_lut[bits], holding)
            held_vec = np.array(
                [((bits >> c) & 1) != 0 for c in range(constants.N_PANELS)],
                dtype=bool,
            )
            digits = constants.ARROW_TO_DIGITS
            still_held = held_vec[None, :] & (digits != 3)
            pressed = (digits == 1) | (digits == 2)
            active_counts = np.sum(still_held | pressed, axis=-1)
            for is_last in (False, True):
                for allow_empty in (False, True):
                    ref_mask = hold_state.valid_action_mask(
                        holding, is_last_step=is_last, allow_empty=allow_empty
                    )
                    np.testing.assert_array_equal(
                        valid_lut[bits, int(is_last), int(allow_empty)], ref_mask
                    )
                    # Every state has at least one legal move and never exceeds 2 active panels.
                    self.assertTrue(bool(np.any(ref_mask)))
                    self.assertTrue(
                        bool(
                            np.all(
                                active_counts[ref_mask] <= hold_state.MAX_ACTIVE_PANELS
                            )
                        )
                    )
                    # Exact Klein-4 mirror equivariance.
                    for mode in constants.MIRROR_MODES:
                        perm = constants.MIRROR_PANEL_PERMS[mode]
                        mir_bits = sum(((bits >> perm[c]) & 1) << c for c in range(4))
                        mir_mask = valid_lut[mir_bits, int(is_last), int(allow_empty)]
                        np.testing.assert_array_equal(
                            mir_mask, ref_mask[constants.MIRROR_TABLES[mode]]
                        )
            jump_m = hold_state.two_foot_jump_mask(bits)
            pure_m = hold_state.two_foot_pure_jump_mask(bits)
            np.testing.assert_array_equal(
                jump_m, hold_state.two_foot_jump_mask_table()[bits]
            )
            np.testing.assert_array_equal(
                pure_m, hold_state.two_foot_pure_jump_mask_table()[bits]
            )
            # Both jump LUTs must be strict subsets of hold-legal non-last actions.
            legal_non_last = valid_lut[bits, 0, 0]
            self.assertTrue(bool(np.all(legal_non_last[jump_m])))
            self.assertTrue(bool(np.all(legal_non_last[pure_m])))
            self.assertTrue(
                bool(np.all(active_counts[jump_m] <= hold_state.MAX_ACTIVE_PANELS))
            )
            self.assertFalse(bool(np.any(pure_m & constants.IS_HOLD_START_CLASS)))
            # fill_valid_action_mask matches valid_action_mask across all states.
            out_buf = np.empty((constants.N_ARROW_CLASSES,), dtype=bool)
            for is_last in (False, True):
                hold_state.fill_valid_action_mask(
                    out_buf, holding, is_last_step=is_last, allow_empty=False
                )
                np.testing.assert_array_equal(out_buf, valid_lut[bits, int(is_last), 0])
            for code in (0, 1, 4, 16, 64, 65, 128, 130, 192, 195):
                nxt_holding = hold_state.update_hold_state(holding, code)
                nxt_bits = int(next_lut[bits, code])
                np.testing.assert_array_equal(vec_lut[nxt_bits], nxt_holding)

        # holding_to_bits handles short arrays and NaN safely.
        self.assertEqual(hold_state.holding_to_bits(np.array([], dtype=np.float32)), 0)
        self.assertEqual(
            hold_state.holding_to_bits(np.array([1.0, float("nan")], dtype=np.float32)),
            1,
        )

        for bad_bits in (-1, 16, True, False, 1.5):
            with self.assertRaises(ValueError):
                hold_state.two_foot_jump_mask(bad_bits)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                hold_state.two_foot_pure_jump_mask(bad_bits)  # type: ignore[arg-type]

        # count_hand_steps catches triples, quads, hold+jumps, and 2-holds+presses,
        # ignores special tokens (256/257/-1) without releasing open holds,
        # while clean release+jump stays 0.
        self.assertEqual(
            hold_state.count_hand_steps(np.array([], dtype=np.int64)), (0, 0)
        )
        # Clean hold on L (2000=128) -> release L + jump DU (3110=212): 0 hands.
        self.assertEqual(
            hold_state.count_hand_steps(np.array([128, 212], dtype=np.int64)), (0, 0)
        )
        # Out-of-range START/BLANK/neg tokens must NOT release the open L hold!
        self.assertEqual(
            hold_state.count_hand_steps(
                np.array([128, 256, 257, -1, 20], dtype=np.int64)
            ),
            (1, 0),
        )
        # Triple (1110=84), quad (1111=85), L hold (128) + DU jump (0110=20) + release (192),
        # L+R hold (2002=130) + D tap (0100=16) + DU jump (0110=20) + release (3003=195).
        self.assertEqual(
            hold_state.count_hand_steps(
                np.array([84, 85, 128, 20, 192, 130, 16, 20, 195], dtype=np.int64)
            ),
            (5, 2),
        )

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
