from __future__ import annotations

import os
import pathlib
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np

from stepcovnet.slot48 import constants, dataset_cache, datasets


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
        cache.prioritize_keys(["s1"])
        cache.get_or_load("s3", lambda: np.ones((2, 4, 8), dtype=np.float32))
        self.assertEqual(cache.cached_song_count, 2)
        self.assertTrue(cache.contains("s1"))
        self.assertFalse(cache.contains("s2"))
        self.assertTrue(cache.contains("s3"))

        tr = np.arange(24, dtype=np.float32).reshape(3, 2, 4)
        self.assertEqual(dataset_cache.slice_or_pad_transient(tr, 5).shape, (5, 2, 4))
        self.assertEqual(dataset_cache.slice_or_pad_transient(tr, 2).shape, (2, 2, 4))
        self.assertEqual(
            dataset_cache.effective_lazy_cache_size(128, has_ssd_cache=False), 128
        )
        self.assertGreater(constants.N_SLOTS, 0)

    def test_lazy_cache_single_flight_and_posix_fadvise(self) -> None:
        cache = dataset_cache.LazyMertBeatCache(max_songs=1)
        load_calls = 0
        barrier = threading.Barrier(4)
        results: list[np.ndarray] = []

        def _slow_loader() -> np.ndarray:
            nonlocal load_calls
            load_calls += 1
            time.sleep(0.02)
            return np.full((2, 4, 4), 7.0, dtype=np.float16)

        def _worker() -> None:
            barrier.wait()
            results.append(cache.get_or_load("shared_song", _slow_loader))

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        self.assertEqual(load_calls, 1)
        self.assertEqual(len(results), 4)
        self.assertTrue(all(r is results[0] for r in results))

        # A failing loader must release waiters so a subsequent load succeeds.
        def _boom() -> np.ndarray:
            raise RuntimeError("boom")

        with self.assertRaisesRegex(RuntimeError, "boom"):
            cache.get_or_load("fail_song", _boom)
        ok_arr = cache.get_or_load(
            "fail_song", lambda: np.ones((2, 4, 4), dtype=np.float16)
        )
        self.assertEqual(ok_arr.shape, (2, 4, 4))

        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = pathlib.Path(tmpdir) / "s1.npy"
            p2 = pathlib.Path(tmpdir) / "s2.npy"
            np.save(p1, np.ones((4, 8, 16), dtype=np.float16))
            np.save(p2, np.ones((4, 8, 16), dtype=np.float16))
            mmap_cache = dataset_cache.LazyMertBeatCache(max_songs=1)
            fadvise_calls: list[int] = []
            real_fadvise = getattr(os, "posix_fadvise", None)
            if real_fadvise is not None:

                def _spy_fadvise(
                    fd: int, offset: int, length: int, advice: int
                ) -> None:
                    fadvise_calls.append(advice)
                    real_fadvise(fd, offset, length, advice)

                with mock.patch(
                    "os.posix_fadvise", side_effect=_spy_fadvise, autospec=True
                ):
                    m1 = mmap_cache.get_or_load(
                        "s1", lambda: np.load(p1, mmap_mode="r")
                    )
                    dataset_cache.warm_mmap_array(m1)
                    self.assertIn(os.POSIX_FADV_WILLNEED, fadvise_calls)
                    mmap_cache.get_or_load("s2", lambda: np.load(p2, mmap_mode="r"))
                    self.assertIn(os.POSIX_FADV_DONTNEED, fadvise_calls)
            self.assertFalse(
                dataset_cache.advise_file_dontneed(pathlib.Path(tmpdir) / "missing.npy")
            )

    def test_lazy_song_loader_skips_ssd_write_when_disk_free_below_floor(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            audio = root / "song.ogg"
            audio.write_bytes(b"")
            mert_path = root / "song.mert.npy"
            np.save(mert_path, np.ones((20, 4), dtype=np.float32))
            cache_dir = root / "ssd_cache"
            cache = dataset_cache.LazyMertBeatCache(max_songs=2)
            beat_times = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
            loader = dataset_cache.make_lazy_song_loader(
                cache=cache,
                song_key="song_a",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                mert_cache_suffix=".mert.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=cache_dir,
            )
            low_usage = types.SimpleNamespace(
                free=dataset_cache.MIN_BEAT_CACHE_FREE_BYTES - 1
            )
            with mock.patch("shutil.disk_usage", return_value=low_usage, autospec=True):
                out = loader(2)
            self.assertEqual(out.shape, (2, 4, 4))
            self.assertEqual(out.dtype, np.float16)
            self.assertEqual(list(cache_dir.glob("*.npy")), [])

    def test_effective_lazy_cache_size_scales_inversely_with_ssl_streams(self) -> None:
        with (
            mock.patch.dict(
                os.environ, {"STEPCOVNET_LAZY_MERT_MAX_SONGS": ""}, clear=False
            ),
            mock.patch.object(
                datasets, "_read_system_ram_gib", return_value=15.0, autospec=True
            ),
        ):
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    128, has_ssd_cache=True, n_ssl_streams=1
                ),
                64,
            )
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    128, has_ssd_cache=True, n_ssl_streams=2
                ),
                32,
            )
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    128, has_ssd_cache=True, n_ssl_streams=3
                ),
                8,
            )
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    128, has_ssd_cache=False, n_ssl_streams=3
                ),
                8,
            )
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    128, has_ssd_cache=True, n_ssl_streams=3, split="val"
                ),
                2,
            )
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    128, has_ssd_cache=True, n_ssl_streams=16
                ),
                8,
            )
        with (
            mock.patch.dict(
                os.environ, {"STEPCOVNET_LAZY_MERT_MAX_SONGS": ""}, clear=False
            ),
            mock.patch.object(
                datasets, "_read_system_ram_gib", return_value=53.0, autospec=True
            ),
        ):
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    256, has_ssd_cache=True, n_ssl_streams=3
                ),
                180,
            )
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    320, has_ssd_cache=True, n_ssl_streams=3
                ),
                180,
            )
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    384, has_ssd_cache=False, n_ssl_streams=2
                ),
                270,
            )
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    256, has_ssd_cache=True, n_ssl_streams=3, split="val"
                ),
                72,
            )
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    256,
                    has_ssd_cache=True,
                    n_ssl_streams=3,
                    n_frames_per_beat=48,
                ),
                90,
            )
        with (
            mock.patch.dict(
                os.environ, {"STEPCOVNET_LAZY_MERT_MAX_SONGS": ""}, clear=False
            ),
            mock.patch.object(
                datasets, "_read_system_ram_gib", return_value=32.0, autospec=True
            ),
        ):
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    256, has_ssd_cache=True, n_ssl_streams=3, split="val"
                ),
                8,
            )
        with (
            mock.patch.dict(
                os.environ, {"STEPCOVNET_LAZY_MERT_MAX_SONGS": ""}, clear=False
            ),
            mock.patch.object(
                datasets, "_read_system_ram_gib", return_value=44.0, autospec=True
            ),
        ):
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    256, has_ssd_cache=True, n_ssl_streams=3, split="val"
                ),
                32,
            )

    def test_resolve_beat_mert_cache_dir_keeps_existing_populated_cache_below_disk_floor(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            xdg = pathlib.Path(tmpdir)
            cache_dir = xdg / "stepcovnet" / "mert_beats_cache" / "v1"
            low_usage = types.SimpleNamespace(
                free=dataset_cache.MIN_BEAT_CACHE_FREE_BYTES - 1
            )
            env = {
                "XDG_CACHE_HOME": str(xdg),
                "STEPCOVNET_BEAT_MERT_CACHE": "",
                "STEPCOVNET_WSL_EXT4_MERT_CACHE": "",
                "STEPCOVNET_BEAT_MERT_CACHE_DIR": "",
                "STEPCOVNET_EXT4_MERT_CACHE_DIR": "",
            }
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch("shutil.disk_usage", return_value=low_usage, autospec=True),
                mock.patch.object(
                    dataset_cache.features,
                    "is_windows_drvfs_path",
                    return_value=False,
                    autospec=True,
                ),
            ):
                # Empty/missing cache directory still respects the disk-free floor.
                self.assertIsNone(dataset_cache.resolve_beat_mert_cache_dir())
                # Once populated by an earlier run, reused sessions keep SSD read hits.
                cache_dir.mkdir(parents=True, exist_ok=True)
                (cache_dir / "existing_tri_abc.npy").write_bytes(b"0")
                self.assertEqual(dataset_cache.resolve_beat_mert_cache_dir(), cache_dir)

    def test_should_materialize_lazy_ssl_in_ram_and_evict_dontneed_on_high_ram(
        self,
    ) -> None:
        with mock.patch.object(
            datasets, "_read_system_ram_gib", return_value=52.0, autospec=True
        ):
            self.assertTrue(dataset_cache.should_materialize_lazy_ssl_in_ram("train"))
            self.assertFalse(dataset_cache.should_materialize_lazy_ssl_in_ram("val"))
            # Single-SSL must also be host-RAM capped when keep_in_ram is active.
            capped_1s = dataset_cache.effective_lazy_cache_size(
                1024,
                has_ssd_cache=True,
                n_ssl_streams=1,
                n_frames_per_beat=48,
                split="train",
            )
            self.assertLess(capped_1s, 1024)
            self.assertGreaterEqual(capped_1s, 128)
        with mock.patch.object(
            datasets, "_read_system_ram_gib", return_value=15.0, autospec=True
        ):
            self.assertFalse(dataset_cache.should_materialize_lazy_ssl_in_ram("train"))

        # Evicted memmaps must call advise_file_dontneed even on high-RAM hosts.
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = pathlib.Path(tmpdir) / "s1.npy"
            p2 = pathlib.Path(tmpdir) / "s2.npy"
            np.save(p1, np.ones((4, 4, 4), dtype=np.float16))
            np.save(p2, np.ones((4, 4, 4), dtype=np.float16))
            dropped: list[object] = []
            with (
                mock.patch.object(
                    datasets, "_read_system_ram_gib", return_value=52.0, autospec=True
                ),
                mock.patch.object(
                    dataset_cache,
                    "advise_file_dontneed",
                    side_effect=dropped.append,
                    autospec=True,
                ),
            ):
                cache = dataset_cache.LazyMertBeatCache(max_songs=1)
                cache.get_or_load("s1", lambda: np.load(p1, mmap_mode="r"))
                cache.get_or_load("s2", lambda: np.load(p2, mmap_mode="r"))
            self.assertEqual([str(p) for p in dropped], [str(p1)])
