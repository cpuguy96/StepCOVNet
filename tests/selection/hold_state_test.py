from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.selection import constants, hold_state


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


if __name__ == "__main__":
    unittest.main()
