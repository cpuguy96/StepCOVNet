"""Mirrored fast unit tests for ``stepcovnet.ddcl.dataset_cache``."""

from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.ddcl import constants, dataset_cache, datasets


class DatasetCacheModuleTest(unittest.TestCase):
    def test_public_all_and_facade_reexports(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in dataset_cache.__all__))
        for sym in dataset_cache.__all__:
            self.assertTrue(hasattr(dataset_cache, sym), msg=sym)
            if sym != "resolve_facade_hook":
                self.assertTrue(hasattr(datasets, sym), msg=sym)

    def test_lazy_cache_eviction_and_transient_padding(self) -> None:
        cache = dataset_cache.LazyMertBeatCache(max_songs=2)
        a = cache.get_or_load("s1", lambda: np.ones((2, 4, 8), dtype=np.float32))
        self.assertEqual(a.shape, (2, 4, 8))
        cache.get_or_load("s2", lambda: np.ones((2, 4, 8), dtype=np.float32))
        cache.get_or_load("s3", lambda: np.ones((2, 4, 8), dtype=np.float32))
        self.assertEqual(cache.cached_song_count, 2)

        tr = np.arange(24, dtype=np.float32).reshape(3, 2, 4)
        self.assertEqual(dataset_cache.slice_or_pad_transient(tr, 5).shape, (5, 2, 4))
        self.assertEqual(dataset_cache.slice_or_pad_transient(tr, 2).shape, (2, 2, 4))
        self.assertEqual(
            dataset_cache.effective_lazy_cache_size(128, has_ssd_cache=False), 128
        )
        self.assertGreater(constants.N_SLOTS, 0)
