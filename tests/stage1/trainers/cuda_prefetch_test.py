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


if __name__ == "__main__":
    unittest.main()
