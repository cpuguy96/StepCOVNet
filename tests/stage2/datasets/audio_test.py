from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.stage2 import constants, datasets
from stepcovnet.stage2.datasets import audio


class SelectionDatasetsAudioTest(unittest.TestCase):
    def test_facade_reexports_match_submodules(self) -> None:
        expected = {
            "SelectionChart",
            "TeacherChartDistribution",
            "TeacherKdBundle",
            "build_aux_features",
            "build_ddcl_future_rhythm",
            "build_ddcl_step_examples",
            "chart_sampling_weights",
            "corrupt_step_audio",
            "gather_ddcl_mert_pooled_windows",
            "gather_step_audio_windows",
            "gather_teacher_probs",
            "load_selection_split",
            "load_teacher_kd_bundle",
            "precompute_selection_aux",
            "sample_ddcl_batch",
            "sample_ddcl_multi_target_batch",
            "sample_sequence_batch",
            "slice_teacher_probs",
        }
        self.assertTrue(expected.issubset(set(datasets.__all__)))
        for name in expected:
            self.assertTrue(hasattr(datasets, name), name)

    def test_song_audio_cache_hit_lru_eviction_and_validation(self) -> None:
        with self.assertRaises(ValueError):
            audio._SongAudioCache(0)

        cache = audio._SongAudioCache(max_songs=2)
        calls = 0

        def _make_loader(val: float):
            def _load() -> np.ndarray:
                nonlocal calls
                calls += 1
                return np.full((4, 3), val, dtype=np.float32)

            return _load

        arr_a = cache.get_or_load("pack/a", _make_loader(1.0))
        self.assertFalse(arr_a.flags.writeable)
        self.assertEqual(cache.cached_song_count, 1)
        arr_a_again = cache.get_or_load("pack/a", _make_loader(99.0))
        self.assertIs(arr_a_again, arr_a)
        self.assertEqual(calls, 1)

        cache.get_or_load("pack/b", _make_loader(2.0))
        # Touch pack/a so pack/b becomes least recently used and gets evicted.
        cache.get_or_load("pack/a", _make_loader(99.0))
        cache.get_or_load("pack/c", _make_loader(3.0))
        self.assertEqual(cache.cached_song_count, 2)
        self.assertIs(cache.get_or_load("pack/a", _make_loader(99.0)), arr_a)
        self.assertEqual(calls, 3)

        cache.get_or_load("pack/b", _make_loader(4.0))
        self.assertEqual(calls, 4)

    def test_gather_step_audio_windows_empty_oob_and_dtypes(self) -> None:
        song_f16 = np.arange(10 * 4, dtype=np.float16).reshape(10, 4)
        empty = audio.gather_step_audio_windows(
            song_f16, np.empty((0,), dtype=np.float64), radius=2
        )
        self.assertEqual(empty.shape, (0, 5, 4))
        self.assertEqual(empty.dtype, np.float16)

        times = np.array([0.0, 0.05, 0.09], dtype=np.float64)
        wins = audio.gather_step_audio_windows(song_f16, times, radius=2, hop_sec=0.01)
        self.assertEqual(wins.shape, (3, 5, 4))
        self.assertEqual(wins.dtype, np.float16)
        # Step 0 has frames -2, -1 out of bounds -> zero-padded; center matches frame 0.
        np.testing.assert_array_equal(wins[0, :2], 0)
        np.testing.assert_array_equal(wins[0, 2], song_f16[0])
        # Step at frame 9 has frames 10, 11 past end -> zero-padded.
        np.testing.assert_array_equal(wins[2, 3:], 0)
        np.testing.assert_array_equal(wins[2, 2], song_f16[9])

        song_int = np.ones((6, 2), dtype=np.int32)
        wins_i = audio.gather_step_audio_windows(
            song_int, np.array([0.02], dtype=np.float64), radius=1, hop_sec=0.01
        )
        self.assertEqual(wins_i.dtype, np.float32)

    def test_gather_ddcl_mert_pooled_windows_empty_and_exact_means(self) -> None:
        song = np.arange(20 * 4, dtype=np.float32).reshape(20, 4)
        empty = audio.gather_ddcl_mert_pooled_windows(
            song, np.empty((0,), dtype=np.float64), radius=2
        )
        self.assertEqual(empty.shape, (0, 2, 4))
        self.assertEqual(empty.dtype, np.float32)

        times = np.array([0.05, 0.10], dtype=np.float64)
        wins = audio.gather_step_audio_windows(song, times, radius=2, hop_sec=0.01)
        pooled = audio.gather_ddcl_mert_pooled_windows(
            song, times, radius=2, hop_sec=0.01
        )
        self.assertEqual(pooled.shape, (2, 2, 4))
        np.testing.assert_allclose(pooled[:, 0], wins[:, :3].mean(axis=1), atol=1e-6)
        np.testing.assert_allclose(pooled[:, 1], wins[:, 2:].mean(axis=1), atol=1e-6)

        song_f16 = song.astype(np.float16)
        pooled_f16 = audio.gather_ddcl_mert_pooled_windows(
            song_f16, times, radius=2, hop_sec=0.01
        )
        self.assertEqual(pooled_f16.dtype, np.float16)
        np.testing.assert_allclose(
            pooled_f16.astype(np.float32), pooled.astype(np.float16), atol=1e-3
        )

    def test_corrupt_step_audio_modes_edge_cases_and_validation(self) -> None:
        x = np.arange(12, dtype=np.float16).reshape(4, 3)
        self.assertIs(audio.corrupt_step_audio(x, constants.GROUNDING_NONE), x)

        zeros = audio.corrupt_step_audio(x, constants.GROUNDING_ZEROS)
        self.assertEqual(zeros.dtype, np.float16)
        np.testing.assert_array_equal(zeros, 0)

        shuf_a = audio.corrupt_step_audio(x, constants.GROUNDING_SHUFFLE, seed=7)
        shuf_b = audio.corrupt_step_audio(x, constants.GROUNDING_SHUFFLE, seed=7)
        np.testing.assert_array_equal(shuf_a, shuf_b)
        self.assertEqual(shuf_a.dtype, np.float16)

        single = x[:1]
        single_out = audio.corrupt_step_audio(
            single, constants.GROUNDING_SHUFFLE, seed=1
        )
        self.assertIsNot(single_out, single)
        np.testing.assert_array_equal(single_out, single)

        with self.assertRaises(ValueError):
            audio.corrupt_step_audio(x, "bad_mode")

    def test_dual_ssl_and_pooled_from_means_edge_cases(self) -> None:
        a = np.ones((6, 3), dtype=np.float32)
        b = np.ones((6, 2), dtype=np.float32)
        with self.assertRaises(ValueError):
            audio.concat_dual_ssl_arrays(a[0], b)
        out = audio.concat_dual_ssl_arrays(a, b, dtype=None)
        self.assertEqual(out.shape, (6, 5))

        song = np.arange(20 * 4, dtype=np.float32).reshape(20, 4)
        empty = audio.ddcl_mert_pooled_from_means(
            song,
            np.empty((0,), dtype=np.float64),
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 4), dtype=np.float32),
            radius=2,
        )
        self.assertEqual(empty.shape, (0, 2, 4))
        r0 = audio.ddcl_mert_pooled_from_means(
            song,
            np.array([0.05], dtype=np.float64),
            np.zeros((1, 4), dtype=np.float32),
            np.zeros((1, 4), dtype=np.float32),
            radius=0,
        )
        self.assertEqual(r0.shape, (1, 2, 4))


if __name__ == "__main__":
    unittest.main()
