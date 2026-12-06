"""Public-API tests for stepcovnet.itgpt.trainers.prefetch."""

from __future__ import annotations

import unittest

from stepcovnet.itgpt.trainers import prefetch


class PrefetchTest(unittest.TestCase):
    def test_public_only_all_exports_and_iter_roundtrip(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in prefetch.__all__))
        for sym in prefetch.__all__:
            self.assertTrue(hasattr(prefetch, sym), sym)

        with self.assertRaises(ValueError):
            prefetch.ThreadedPrefetchIter(iter([1]), max_prefetch=0)

        it = prefetch.ThreadedPrefetchIter(iter([10, 20, 30]), max_prefetch=2)
        try:
            self.assertEqual(list(it), [10, 20, 30])
        finally:
            it.close()
