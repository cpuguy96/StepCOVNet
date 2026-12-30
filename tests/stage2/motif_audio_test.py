from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.stage2 import constants, motif_audio


class SelectionMotifAudioTest(unittest.TestCase):
    def test_low_level_norm_clip_and_circular_phase_helpers(self) -> None:
        x = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
        normed = motif_audio._l2_normalize_rows(x)
        np.testing.assert_allclose(normed[0], [0.6, 0.8], atol=1e-6)
        np.testing.assert_allclose(normed[1], [0.0, 0.0], atol=1e-6)

        z_const = motif_audio._clipped_zscore(np.full(5, 2.0, dtype=np.float32))
        np.testing.assert_array_equal(z_const, 0.0)
        z_var = motif_audio._clipped_zscore(
            np.array([-100.0, 0.0, 0.0, 100.0], dtype=np.float32)
        )
        self.assertTrue(np.all(np.abs(z_var) <= 1.0 + 1e-6))

        ph = np.array([0.05, 0.95], dtype=np.float32)
        diff = motif_audio._circular_phase_diff(ph[:, None], ph[None, :])
        np.testing.assert_allclose(diff[0, 1], 0.1, atol=1e-6)

    def test_mert_accent_sustain_and_future_rhythm_features(self) -> None:
        song = np.arange(300 * 6, dtype=np.float32).reshape(300, 6) / 300.0
        times = np.array([0.2, 0.6, 1.0, 1.4], dtype=np.float64)
        dp = np.array([0.0, 0.25, 0.25, 1.0], dtype=np.float32)
        dn = np.array([0.25, 0.25, 1.0, 0.0], dtype=np.float32)

        acc = motif_audio.compute_mert_accent_features(song, times, radius=2)
        self.assertEqual(acc.shape, (4, motif_audio.MERT_ACCENT_DIM))
        np.testing.assert_array_equal(
            motif_audio.compute_mert_accent_features(None, times),
            np.zeros((4, motif_audio.MERT_ACCENT_DIM), dtype=np.float32),
        )
        single = motif_audio.compute_mert_accent_features(
            song, times[:1], radius=2, audio_corruption="shuffle", corruption_seed=3
        )
        self.assertEqual(single.shape, (1, motif_audio.MERT_ACCENT_DIM))

        s2n = motif_audio.compute_sustain_to_next_features(
            song, times, dp, dn, radius=2
        )
        self.assertEqual(s2n.shape, (4, motif_audio.SUSTAIN_TO_NEXT_DIM))
        np.testing.assert_array_equal(
            motif_audio.compute_sustain_to_next_features(None, times, dp, dn)[:, :2],
            0.0,
        )
        np.testing.assert_array_equal(
            motif_audio.compute_sustain_to_next_features(None, times, dp, dn)[:, 2:],
            s2n[:, 2:],
        )
        s2n_zeros = motif_audio.compute_sustain_to_next_features(
            song, times, dp, dn, radius=2, audio_corruption="zeros"
        )
        np.testing.assert_array_equal(s2n_zeros[:, :2], 0.0)
        np.testing.assert_array_equal(s2n_zeros[:, 2:], s2n[:, 2:])
        s2n_shuf = motif_audio.compute_sustain_to_next_features(
            song, times, dp, dn, radius=2, audio_corruption="shuffle", corruption_seed=5
        )
        self.assertEqual(s2n_shuf.shape, (4, motif_audio.SUSTAIN_TO_NEXT_DIM))
        self.assertEqual(
            motif_audio.compute_sustain_to_next_features(
                song, np.empty(0, dtype=np.float64), np.empty(0), np.empty(0)
            ).shape,
            (0, motif_audio.SUSTAIN_TO_NEXT_DIM),
        )

        # Bogus grounding mode raises ValueError via constants validation.
        with self.assertRaises(ValueError):
            motif_audio.compute_sustain_to_next_features(
                song, times, dp, dn, audio_corruption="bogus"
            )

        dp_long = np.array([0.0, 0.25, 0.25, 0.25, 1.0, 0.25, 0.25], dtype=np.float32)
        dn_long = np.array([0.25, 0.25, 0.25, 1.0, 0.25, 0.25, 0.0], dtype=np.float32)
        fr = motif_audio.compute_future_rhythm_lookahead_features(dp_long, dn_long)
        self.assertEqual(fr.shape, (7, motif_audio.FUTURE_RHYTHM_LOOKAHEAD_DIM))
        self.assertEqual(
            motif_audio.compute_future_rhythm_lookahead_features(
                np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
            ).shape,
            (0, motif_audio.FUTURE_RHYTHM_LOOKAHEAD_DIM),
        )
        self.assertEqual(constants.MERT_ACCENT_DIM, motif_audio.MERT_ACCENT_DIM)

    def test_empty_clipped_zscore_frame_norms_and_short_sustain_features(self) -> None:
        self.assertEqual(
            motif_audio._clipped_zscore(np.zeros((0,), dtype=np.float32)).size, 0
        )
        empty_song = np.zeros((0, 4), dtype=np.float32)
        self.assertEqual(motif_audio.compute_song_frame_norms(empty_song).size, 0)
        song = np.ones((20, 4), dtype=np.float32)
        # Empty indices returns immediately; sparse indices (< 60%) hits sparse loop;
        # dense indices (>= 60%) falls through to full-chunk loop.
        self.assertEqual(
            motif_audio.compute_song_frame_norms(
                song, indices=np.zeros((0,), dtype=np.int64)
            ).shape,
            (20,),
        )
        dense_norms = motif_audio.compute_song_frame_norms(
            song, indices=np.arange(15, dtype=np.int64), chunk_frames=8
        )
        np.testing.assert_allclose(dense_norms, 2.0, atol=1e-6)
        sparse_norms = motif_audio.compute_song_frame_norms(
            song, indices=np.array([0, 5], dtype=np.int64)
        )
        np.testing.assert_allclose(sparse_norms[[0, 5]], 2.0, atol=1e-6)
        song_f16 = song.astype(np.float16)
        np.testing.assert_allclose(
            motif_audio.compute_song_frame_norms(song_f16, chunk_frames=8),
            2.0,
            atol=1e-5,
        )
        sparse_f16 = motif_audio.compute_song_frame_norms(
            song_f16, indices=np.array([0, 5], dtype=np.int64)
        )
        np.testing.assert_allclose(sparse_f16[[0, 5]], 2.0, atol=1e-5)

        # n_steps == 1 and n_steps == 2 skip out[:-1, 3] / out[:-2, 4] slices.
        s2n_1 = motif_audio.compute_sustain_to_next_features(
            song,
            np.array([0.1], dtype=np.float64),
            np.array([0.0], dtype=np.float32),
            np.array([0.5], dtype=np.float32),
        )
        self.assertEqual(s2n_1.shape, (1, motif_audio.SUSTAIN_TO_NEXT_DIM))
        s2n_2 = motif_audio.compute_sustain_to_next_features(
            song,
            np.array([0.1, 0.2], dtype=np.float64),
            np.array([0.0, 0.5], dtype=np.float32),
            np.array([0.5, 0.0], dtype=np.float32),
        )
        self.assertEqual(s2n_2.shape, (2, motif_audio.SUSTAIN_TO_NEXT_DIM))


if __name__ == "__main__":
    unittest.main()
