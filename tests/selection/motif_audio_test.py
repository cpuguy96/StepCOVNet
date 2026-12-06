from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.selection import constants
from stepcovnet.selection.motif_audio import (
    FUTURE_RHYTHM_LOOKAHEAD_DIM,
    MERT_ACCENT_DIM,
    SUSTAIN_TO_NEXT_DIM,
    _circular_phase_diff,
    _clipped_zscore,
    _l2_normalize_rows,
    compute_future_rhythm_lookahead_features,
    compute_mert_accent_features,
    compute_sustain_to_next_features,
)


class SelectionMotifAudioTest(unittest.TestCase):
    def test_low_level_norm_clip_and_circular_phase_helpers(self) -> None:
        x = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
        normed = _l2_normalize_rows(x)
        np.testing.assert_allclose(normed[0], [0.6, 0.8], atol=1e-6)
        np.testing.assert_allclose(normed[1], [0.0, 0.0], atol=1e-6)

        z_const = _clipped_zscore(np.full(5, 2.0, dtype=np.float32))
        np.testing.assert_array_equal(z_const, 0.0)
        z_var = _clipped_zscore(np.array([-100.0, 0.0, 0.0, 100.0], dtype=np.float32))
        self.assertTrue(np.all(np.abs(z_var) <= 1.0 + 1e-6))

        ph = np.array([0.05, 0.95], dtype=np.float32)
        diff = _circular_phase_diff(ph[:, None], ph[None, :])
        np.testing.assert_allclose(diff[0, 1], 0.1, atol=1e-6)

    def test_mert_accent_sustain_and_future_rhythm_features(self) -> None:
        song = np.arange(300 * 6, dtype=np.float32).reshape(300, 6) / 300.0
        times = np.array([0.2, 0.6, 1.0, 1.4], dtype=np.float64)
        dp = np.array([0.0, 0.25, 0.25, 1.0], dtype=np.float32)
        dn = np.array([0.25, 0.25, 1.0, 0.0], dtype=np.float32)

        acc = compute_mert_accent_features(song, times, radius=2)
        self.assertEqual(acc.shape, (4, MERT_ACCENT_DIM))
        np.testing.assert_array_equal(
            compute_mert_accent_features(None, times),
            np.zeros((4, MERT_ACCENT_DIM), dtype=np.float32),
        )
        single = compute_mert_accent_features(
            song, times[:1], radius=2, audio_corruption="shuffle", corruption_seed=3
        )
        self.assertEqual(single.shape, (1, MERT_ACCENT_DIM))

        s2n = compute_sustain_to_next_features(song, times, dp, dn, radius=2)
        self.assertEqual(s2n.shape, (4, SUSTAIN_TO_NEXT_DIM))
        np.testing.assert_array_equal(
            compute_sustain_to_next_features(None, times, dp, dn)[:, :2],
            0.0,
        )
        np.testing.assert_array_equal(
            compute_sustain_to_next_features(None, times, dp, dn)[:, 2:],
            s2n[:, 2:],
        )
        s2n_zeros = compute_sustain_to_next_features(
            song, times, dp, dn, radius=2, audio_corruption="zeros"
        )
        np.testing.assert_array_equal(s2n_zeros[:, :2], 0.0)
        np.testing.assert_array_equal(s2n_zeros[:, 2:], s2n[:, 2:])
        s2n_shuf = compute_sustain_to_next_features(
            song, times, dp, dn, radius=2, audio_corruption="shuffle", corruption_seed=5
        )
        self.assertEqual(s2n_shuf.shape, (4, SUSTAIN_TO_NEXT_DIM))
        self.assertEqual(
            compute_sustain_to_next_features(
                song, np.empty(0, dtype=np.float64), np.empty(0), np.empty(0)
            ).shape,
            (0, SUSTAIN_TO_NEXT_DIM),
        )

        # Bogus grounding mode raises ValueError via constants validation.
        with self.assertRaises(ValueError):
            compute_sustain_to_next_features(
                song, times, dp, dn, audio_corruption="bogus"
            )

        dp_long = np.array([0.0, 0.25, 0.25, 0.25, 1.0, 0.25, 0.25], dtype=np.float32)
        dn_long = np.array([0.25, 0.25, 0.25, 1.0, 0.25, 0.25, 0.0], dtype=np.float32)
        fr = compute_future_rhythm_lookahead_features(dp_long, dn_long)
        self.assertEqual(fr.shape, (7, FUTURE_RHYTHM_LOOKAHEAD_DIM))
        self.assertEqual(
            compute_future_rhythm_lookahead_features(
                np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
            ).shape,
            (0, FUTURE_RHYTHM_LOOKAHEAD_DIM),
        )
        self.assertEqual(constants.MERT_ACCENT_DIM, MERT_ACCENT_DIM)


if __name__ == "__main__":
    unittest.main()
