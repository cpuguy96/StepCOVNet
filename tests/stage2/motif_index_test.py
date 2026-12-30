from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.stage2 import motif_index


class SelectionMotifIndexTest(unittest.TestCase):
    def test_select_top_k_masked_and_empty_none_inputs(self) -> None:
        sims = np.array([[0.2, 0.9, 0.5, 0.8]], dtype=np.float32)
        mask = np.array([[True, True, False, True]])
        top_idx, top_val = motif_index._select_top_k_masked(
            sims, mask, min_sim=0.5, top_k=2
        )
        np.testing.assert_array_equal(top_idx, [[1, 3]])
        np.testing.assert_allclose(top_val, [[0.9, 0.8]], atol=1e-6)

        all_false = np.zeros_like(mask)
        top_empty, val_empty = motif_index._select_top_k_masked(
            sims, all_false, min_sim=0.5, top_k=2
        )
        np.testing.assert_array_equal(top_empty, [[-1, -1]])
        np.testing.assert_array_equal(val_empty, 0.0)

        times = np.array([0.5, 1.0, 1.5], dtype=np.float64)
        beats = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        bp = np.zeros(3, dtype=np.float32)
        dp = np.array([0.0, 1.0, 1.0], dtype=np.float32)
        dn = np.array([1.0, 1.0, 0.0], dtype=np.float32)

        idx_none = motif_index.compute_causal_motif_index(
            None, times, beats, bp, dp, dn, bpm=120.0, top_k=2
        )
        self.assertTrue(np.all(idx_none.match_idx == -1))
        assert idx_none.cand_idx is not None
        self.assertEqual(idx_none.cand_idx.shape, (3, 2))

        idx_empty = motif_index.compute_causal_motif_index(
            np.ones((50, 4), dtype=np.float32),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
            bpm=120.0,
        )
        self.assertEqual(idx_empty.match_idx.shape, (0,))

    def test_causal_motif_index_topk_fallback_corruption_and_candidate_tables(
        self,
    ) -> None:
        rng = np.random.default_rng(17)
        period = 200
        base = rng.standard_normal((period, 8)).astype(np.float32)
        song = np.tile(base, (5, 1))[:900]
        # 120 BPM => 0.5s per beat; steps separated by 1 beat = 50 frames.
        beats = np.arange(2.0, 14.0, 1.0, dtype=np.float64)
        times = beats * 0.5
        bp = np.zeros(len(beats), dtype=np.float32)
        dp = np.ones(len(beats), dtype=np.float32)
        dn = np.ones(len(beats), dtype=np.float32)

        idx = motif_index.compute_causal_motif_index(
            song,
            times,
            beats,
            bp,
            dp,
            dn,
            bpm=120.0,
            min_lag_beats=4.0,
            min_sim=0.7,
            top_k=3,
            fallback_min_lag_beats=2.0,
            fallback_min_sim=0.7,
        )
        self.assertEqual(idx.match_idx.shape, (len(beats),))
        c_idx, c_sim, c_lag = motif_index._candidate_tables(idx)
        self.assertEqual(c_idx.shape, (len(beats), 3))
        self.assertEqual(c_sim.shape, c_idx.shape)
        self.assertEqual(c_lag.shape, c_idx.shape)
        self.assertGreater(int(idx.match_idx[6]), -1)

        idx_zeros = motif_index.compute_causal_motif_index(
            song,
            times,
            beats,
            bp,
            dp,
            dn,
            bpm=120.0,
            audio_corruption="zeros",
        )
        self.assertTrue(np.all(idx_zeros.match_idx == -1))

        idx_shuf = motif_index.compute_causal_motif_index(
            song,
            times,
            beats,
            bp,
            dp,
            dn,
            bpm=120.0,
            audio_corruption="shuffle",
            corruption_seed=9,
        )
        self.assertEqual(idx_shuf.match_idx.shape, (len(beats),))

        with self.assertRaises(ValueError):
            motif_index.compute_causal_motif_index(
                song, times, beats, bp, dp, dn, bpm=120.0, audio_corruption="bad"
            )

        # Empty similarity matrix branch in _select_top_k_masked.
        e_idx, e_sim = motif_index._select_top_k_masked(
            np.zeros((0, 0), dtype=np.float32),
            np.zeros((0, 0), dtype=bool),
            min_sim=0.5,
            top_k=2,
        )
        self.assertEqual(e_idx.shape, (0, 2))
        self.assertEqual(e_sim.shape, (0, 2))

        # Fallback min lag when every row already has a primary match (no_primary all False).
        fb_skip = motif_index.compute_causal_motif_index(
            np.tile(base, (5, 1))[:900],
            times,
            beats,
            bp,
            dp,
            dn,
            bpm=120.0,
            min_lag_beats=1.0,
            min_sim=-1.0,
            top_k=1,
            fallback_min_lag_beats=0.5,
        )
        self.assertEqual(fb_skip.match_idx.shape, (len(beats),))

    def test_compute_song_motif_embeddings_fp16_matches_fp32(self) -> None:
        rng = np.random.default_rng(5)
        song_f16 = rng.standard_normal((32, 8)).astype(np.float16)
        embs_f16 = motif_index.compute_song_motif_embeddings(song_f16)
        embs_f32 = motif_index.compute_song_motif_embeddings(
            song_f16.astype(np.float32)
        )
        np.testing.assert_allclose(embs_f16, embs_f32, atol=1e-5)

        song_3d_f16 = rng.standard_normal((16, 3, 6)).astype(np.float16)
        embs_3d_f16 = motif_index.compute_song_motif_embeddings(song_3d_f16)
        embs_3d_f32 = motif_index.compute_song_motif_embeddings(
            song_3d_f16.astype(np.float32)
        )
        np.testing.assert_allclose(embs_3d_f16, embs_3d_f32, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
