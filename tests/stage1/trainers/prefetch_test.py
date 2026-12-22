from __future__ import annotations

import unittest

from stepcovnet.stage1.trainers import prefetch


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

    def test_close_while_producer_blocked_on_full_queue(self) -> None:
        import queue
        import threading
        from unittest import mock

        orig_put = queue.Queue.put
        hit_full = threading.Event()
        release_put = threading.Event()
        seen_full: set[int] = set()

        def _block_on_second_put(
            self_q: queue.Queue[object], item: object, *a: object, **kw: object
        ) -> None:
            if id(self_q) not in seen_full:
                seen_full.add(id(self_q))
                orig_put(self_q, item, *a, **kw)  # type: ignore[arg-type]
                return
            hit_full.set()
            release_put.wait(timeout=1.0)
            raise queue.Full

        def _many() -> object:
            yield 1
            yield 2
            yield 3

        with mock.patch.object(
            queue.Queue, "put", side_effect=_block_on_second_put, autospec=True
        ):
            it = prefetch.ThreadedPrefetchIter(iter(_many()), max_prefetch=1)  # type: ignore[arg-type]
            self.assertTrue(hit_full.wait(timeout=1.0))
            it.close()
            release_put.set()
        with self.assertRaises(StopIteration):
            next(it)
