from __future__ import annotations

import types
import unittest
from unittest import mock

import torch

from stepcovnet.stage1.trainers import cuda_prefetch


class CudaPrefetchTest(unittest.TestCase):
    def test_public_all_and_ram_slab_sizing(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in cuda_prefetch.__all__))
        for sym in cuda_prefetch.__all__:
            self.assertTrue(hasattr(cuda_prefetch, sym), sym)
        self.assertEqual(
            cuda_prefetch.default_max_pinned_slab_bytes(ram_gib=15.0),
            0,
        )
        self.assertEqual(
            cuda_prefetch.default_max_pinned_slab_bytes(ram_gib=32.0),
            768 * 1024 * 1024,
        )
        self.assertEqual(
            cuda_prefetch.default_max_pinned_slab_bytes(ram_gib=52.0),
            1408 * 1024 * 1024,
        )
        self.assertFalse(
            cuda_prefetch.should_use_cuda_async_prefetch(torch.device("cpu"))
        )
        self.assertFalse(
            cuda_prefetch.should_use_cuda_async_prefetch(
                torch.device("cuda"), is_tpu=True
            )
        )
        with (
            mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
            mock.patch(
                "torch.cuda.get_device_properties",
                return_value=types.SimpleNamespace(total_memory=4 * 1024**3),
                autospec=True,
            ),
        ):
            self.assertFalse(
                cuda_prefetch.should_use_cuda_async_prefetch(torch.device("cuda", 0))
            )
        with (
            mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
            mock.patch(
                "torch.cuda.get_device_properties",
                return_value=types.SimpleNamespace(total_memory=8 * 1024**3),
                autospec=True,
            ),
        ):
            self.assertTrue(
                cuda_prefetch.should_use_cuda_async_prefetch(torch.device("cuda", 0))
            )

    def test_pinned_slab_pair_reuses_cap_and_falls_back_when_oversized(self) -> None:
        pool = cuda_prefetch._PinnedSlabPair(max_slab_bytes=128)
        t1 = torch.arange(8, dtype=torch.float32)  # 32 bytes
        t2 = torch.arange(16, dtype=torch.float16)  # 32 bytes
        with mock.patch(
            "torch.empty",
            side_effect=lambda n, dtype=torch.uint8, pin_memory=False: torch.zeros(
                n, dtype=dtype
            ),
            autospec=True,
        ):
            staged = pool.stage_batch_tensors(0, [t1, t2])
            self.assertEqual(len(staged), 2)
            self.assertTrue(torch.equal(staged[0], t1))
            self.assertTrue(torch.equal(staged[1], t2))
            slab_ref = pool._slabs[0]
            self.assertIsNotNone(slab_ref)
            # Re-staging same/smaller batch reuses the existing slab without reallocating.
            staged2 = pool.stage_batch_tensors(0, [t1])
            self.assertIs(pool._slabs[0], slab_ref)
            self.assertTrue(torch.equal(staged2[0], t1))
            # Oversized batch falls back cleanly to original tensors.
            big = torch.zeros(64, dtype=torch.float32)  # 256 bytes > 128 cap
            fallback = pool.stage_batch_tensors(1, [big])
            self.assertIs(fallback[0], big)
            self.assertIsNone(pool._slabs[1])
            # Already-pinned contiguous tensors bypass slab copy (zero-copy passthrough).
            pinned_mock = torch.arange(8, dtype=torch.float32)
            with mock.patch.object(
                torch.Tensor, "is_pinned", return_value=True, autospec=True
            ):
                passthru = pool.stage_batch_tensors(1, [pinned_mock])
            self.assertIs(passthru[0], pinned_mock)
            self.assertIsNone(pool._slabs[1])
            pool.release()
            self.assertEqual(pool._slabs, [None, None])

    def test_pinned_slab_pair_rounds_pow2_and_releases_old_slab_before_grow(
        self,
    ) -> None:
        pool = cuda_prefetch._PinnedSlabPair(max_slab_bytes=512)
        alloc_sizes: list[int] = []
        old_cleared_before_alloc: list[bool] = []

        def _fake_empty(
            n: int, dtype: torch.dtype = torch.uint8, pin_memory: bool = False
        ) -> torch.Tensor:
            del pin_memory
            alloc_sizes.append(int(n))
            old_cleared_before_alloc.append(pool._slabs[0] is None)
            return torch.zeros(n, dtype=dtype)

        with mock.patch("torch.empty", side_effect=_fake_empty, autospec=True):
            # 48 bytes -> rounded up to next pow2 (64) to match CachingHostAllocator.
            t_small = torch.arange(12, dtype=torch.float32)  # 48 bytes
            pool.stage_batch_tensors(0, [t_small])
            self.assertEqual(alloc_sizes, [64])
            # 60 bytes still fits inside the 64-byte pow2 slab with zero reallocation.
            t_med = torch.arange(15, dtype=torch.float32)  # 60 bytes
            pool.stage_batch_tensors(0, [t_med])
            self.assertEqual(alloc_sizes, [64])
            # Growing past 64 bytes drops slot 0 reference BEFORE allocating new 128B slab.
            t_grow = torch.arange(24, dtype=torch.float32)  # 96 bytes -> 128B pow2
            pool.stage_batch_tensors(0, [t_grow])
            self.assertEqual(alloc_sizes, [64, 128])
            self.assertEqual(old_cleared_before_alloc, [True, True])

    def test_cuda_async_prefetcher_rejects_non_cuda_device(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires CUDA"):
            cuda_prefetch.CudaAsyncBatchPrefetcher(iter([]), torch.device("cpu"))

    def test_cpu_reachable_edge_fallbacks(self) -> None:
        with (
            mock.patch("torch.cuda.is_available", return_value=True, autospec=True),
            mock.patch(
                "torch.cuda.get_device_properties",
                side_effect=RuntimeError("no device"),
                autospec=True,
            ),
        ):
            self.assertFalse(
                cuda_prefetch.should_use_cuda_async_prefetch(torch.device("cuda", 0))
            )

        pool_zero = cuda_prefetch._PinnedSlabPair(max_slab_bytes=0)
        t = torch.arange(4, dtype=torch.float32)
        self.assertIs(pool_zero.stage_batch_tensors(0, [t])[0], t)

        pool = cuda_prefetch._PinnedSlabPair(max_slab_bytes=128)
        with mock.patch(
            "torch.empty", side_effect=RuntimeError("pin failed"), autospec=True
        ):
            self.assertIs(pool.stage_batch_tensors(0, [t])[0], t)
        with mock.patch(
            "torch.empty",
            side_effect=lambda n, dtype=torch.uint8, pin_memory=False: torch.zeros(
                n, dtype=dtype
            ),
            autospec=True,
        ):
            empty_t = torch.zeros(0, dtype=torch.float32)
            staged = pool.stage_batch_tensors(0, [empty_t, t])
            self.assertIs(staged[0], empty_t)
            self.assertTrue(torch.equal(staged[1], t))

    def test_cuda_async_prefetcher_simulated_on_cpu(self) -> None:
        import contextlib
        import queue

        class _FakeStream:
            def __init__(self, device: object = None) -> None:
                self.device = device
                self.waited: list[object] = []

            def wait_event(self, ev: object) -> None:
                self.waited.append(ev)

        class _FakeEvent:
            def __init__(self) -> None:
                self.recorded: list[object] = []
                self.sync_count = 0

            def record(self, stream: object) -> None:
                self.recorded.append(stream)

            def synchronize(self) -> None:
                self.sync_count += 1

        orig_to = torch.Tensor.to

        def _fake_to(
            self_t: torch.Tensor, *args: object, **kwargs: object
        ) -> torch.Tensor:
            if args and isinstance(args[0], torch.device) and args[0].type == "cuda":
                kwargs.pop("non_blocking", None)
                return orig_to(self_t, *args[1:], **kwargs)  # type: ignore[arg-type]
            return orig_to(self_t, *args, **kwargs)  # type: ignore[arg-type]

        def _batches():
            yield (
                {
                    "audio": torch.ones((1, 2, 4), dtype=torch.float32),
                    "meta": "ok",
                    "_teacher_probs": torch.zeros((1, 2, 4), dtype=torch.float16),
                    "_hold_dur_targets": torch.zeros((1, 2, 4), dtype=torch.int32),
                },
                torch.zeros((1, 2, 48), dtype=torch.float32),
                torch.ones((1, 2), dtype=torch.float32),
                torch.zeros((1, 2, 48, 4), dtype=torch.float32),
            )
            yield (
                {"audio": torch.ones((1, 2, 4), dtype=torch.float32)},
                torch.zeros((1, 2, 48), dtype=torch.float32),
                torch.ones((1, 2), dtype=torch.float32),
            )
            yield (
                {"audio": torch.ones((1, 2, 4), dtype=torch.float32)},
                torch.zeros((1, 2, 48), dtype=torch.float32),
                torch.ones((1, 2), dtype=torch.float32),
            )

        fake_compute = _FakeStream()
        with (
            mock.patch.object(torch.cuda, "Stream", new=_FakeStream),
            mock.patch.object(torch.cuda, "Event", new=_FakeEvent),
            mock.patch.object(
                torch.cuda,
                "stream",
                side_effect=lambda s: contextlib.nullcontext(),
                autospec=True,
            ),
            mock.patch.object(
                torch.cuda,
                "current_stream",
                side_effect=lambda dev: fake_compute,
                autospec=True,
            ),
            mock.patch.object(torch.Tensor, "to", new=_fake_to),
            mock.patch.object(
                torch.Tensor,
                "record_stream",
                new=lambda self_t, s: None,
            ),
        ):
            pf = cuda_prefetch.CudaAsyncBatchPrefetcher(
                _batches(),
                torch.device("cuda", 0),
                audio_dtype=torch.float16,
                max_slab_bytes=0,
            )
            got = list(iter(pf))
            self.assertEqual(len(got), 3)
            self.assertEqual(got[0][0]["audio"].dtype, torch.float16)
            self.assertEqual(got[0][0]["_teacher_probs"].dtype, torch.float32)
            self.assertEqual(got[0][0]["_hold_dur_targets"].dtype, torch.long)
            self.assertEqual(len(got[0]), 4)
            self.assertEqual(len(got[1]), 3)
            # Calling next after exhaustion raises StopIteration (281).
            with self.assertRaises(StopIteration):
                next(pf)
            pf.close()

            # Error propagation branch (273-274, 285-286).
            def _bad_gen():
                raise RuntimeError("boom")
                yield

            pf_err = cuda_prefetch.CudaAsyncBatchPrefetcher(
                _bad_gen(),
                torch.device("cuda", 0),
                max_slab_bytes=0,
            )
            with self.assertRaisesRegex(RuntimeError, "boom"):
                next(pf_err)
            pf_err.close()

            # _put_item full-queue retry & stop-exit (185-191, 267-268) + close drain & slot_event sync (298-315).
            import threading

            def _many():
                for _ in range(6):
                    yield (
                        {"audio": torch.zeros((1, 2, 4))},
                        torch.zeros((1, 2, 48)),
                        torch.ones((1, 2)),
                    )

            orig_put = queue.Queue.put
            orig_join = threading.Thread.join
            put_calls = 0
            blocked_ev = threading.Event()
            release_ev = threading.Event()

            def _full_then_stop_put(
                self_q: queue.Queue[object], item: object, *a: object, **kw: object
            ) -> None:
                nonlocal put_calls
                put_calls += 1
                if put_calls == 1:
                    orig_put(self_q, item, *a, **kw)  # type: ignore[arg-type]
                    return
                blocked_ev.set()
                release_ev.wait(timeout=5.0)
                raise queue.Full

            def _release_on_join(
                self_t: threading.Thread, *a: object, **kw: object
            ) -> None:
                release_ev.set()
                orig_join(self_t, *a, **kw)  # type: ignore[arg-type]

            with (
                mock.patch.object(
                    queue.Queue, "put", side_effect=_full_then_stop_put, autospec=True
                ),
                mock.patch.object(
                    threading.Thread,
                    "join",
                    side_effect=_release_on_join,
                    autospec=True,
                ),
            ):
                pf_close = cuda_prefetch.CudaAsyncBatchPrefetcher(
                    _many(),
                    torch.device("cuda", 0),
                    max_slab_bytes=0,
                )
                try:
                    self.assertTrue(blocked_ev.wait(timeout=5.0))
                    # Hold the producer blocked across close()'s is_alive() check so
                    # close() deterministically enters join(), which releases the put
                    # after _stop_event is set -> _put_item retries queue.Full -> False.
                    pf_close.close()
                finally:
                    release_ev.set()
                    pf_close.close()

            # Close deterministically right after item 1 is enqueued so _producer exits at loop guard (252->exit).
            pf_holder: list[cuda_prefetch.CudaAsyncBatchPrefetcher] = []
            ready_ev = threading.Event()
            stopped_ev = threading.Event()

            def _put_then_close(
                self_q: queue.Queue[object], item: object, *a: object, **kw: object
            ) -> None:
                orig_put(self_q, item, *a, **kw)  # type: ignore[arg-type]
                if pf_holder and not stopped_ev.is_set():
                    pf_holder[0]._stop_event.set()
                    stopped_ev.set()

            def _two_items():
                if not ready_ev.wait(timeout=5.0):
                    raise RuntimeError("timed out waiting for pf_holder setup")
                yield (
                    {"audio": torch.zeros((1, 2, 4))},
                    torch.zeros((1, 2, 48)),
                    torch.ones((1, 2)),
                )
                yield (
                    {"audio": torch.zeros((1, 2, 4))},
                    torch.zeros((1, 2, 48)),
                    torch.ones((1, 2)),
                )

            with mock.patch.object(
                queue.Queue, "put", side_effect=_put_then_close, autospec=True
            ):
                pf_stop = cuda_prefetch.CudaAsyncBatchPrefetcher(
                    _two_items(),
                    torch.device("cuda", 0),
                    max_slab_bytes=0,
                )
                pf_holder.append(pf_stop)
                ready_ev.set()
                self.assertTrue(stopped_ev.wait(timeout=5.0))
                pf_stop.close()


if __name__ == "__main__":
    unittest.main()
