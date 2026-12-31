from __future__ import annotations

import dataclasses
import os
import pathlib
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np
import pytest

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
                datasets, "read_system_ram_gib", return_value=32.0, autospec=True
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
                # Nested missing XDG_CACHE_HOME walks up to existing parent for disk_usage.
                with mock.patch.dict(
                    os.environ,
                    {"XDG_CACHE_HOME": str(xdg / "missing_a" / "missing_b")},
                    clear=False,
                ):
                    self.assertIsNone(dataset_cache.resolve_beat_mert_cache_dir())
                # Non-existent override dir skips startup budget prune cleanly.
                missing_override = xdg / "override_not_created"
                with mock.patch.dict(
                    os.environ,
                    {"STEPCOVNET_BEAT_MERT_CACHE_DIR": str(missing_override)},
                    clear=False,
                ):
                    self.assertEqual(
                        dataset_cache.resolve_beat_mert_cache_dir(), missing_override
                    )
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

    def test_beat_mert_cache_prunes_stale_files_and_caps_writes_by_max_gib(
        self,
    ) -> None:
        from stepcovnet.core import disk_cache

        disk_cache.reset_dir_size_tracker()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            cache_dir = root / "beat_cache"
            cache_dir.mkdir()
            stale = cache_dir / "stale_old.npy"
            stale.write_bytes(b"x" * 4096)
            old_ts = time.time() - 3600
            os.utime(stale, (old_ts, old_ts))

            tiny_gib = str(1024 / float(1024**3))
            env = {
                "STEPCOVNET_BEAT_MERT_CACHE_DIR": str(cache_dir),
                "STEPCOVNET_BEAT_MERT_CACHE": "",
                "STEPCOVNET_WSL_EXT4_MERT_CACHE": "",
                disk_cache.BEAT_MERT_CACHE_MAX_GIB_ENV_VAR: tiny_gib,
            }
            with mock.patch.dict(os.environ, env, clear=False):
                resolved = dataset_cache.resolve_beat_mert_cache_dir()
                self.assertEqual(resolved, cache_dir)
                self.assertFalse(stale.exists())

                # Hot loader respects max_bytes cap without evicting fresh files.
                audio = root / "song.ogg"
                audio.write_bytes(b"")
                mert_path = root / "song.mert.npy"
                np.save(mert_path, np.ones((20, 64), dtype=np.float32))
                loader = dataset_cache.make_lazy_song_loader(
                    cache=dataset_cache.LazyMertBeatCache(max_songs=2),
                    song_key="song_cap",
                    audio_key=str(audio),
                    beat_times=np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
                    n_frames=4,
                    mert_cache_suffix=".mert.npy",
                    mert_cache_dtype="float32",
                    beat_cache_dir=cache_dir,
                )
                plenty_free = types.SimpleNamespace(
                    free=dataset_cache.MIN_BEAT_CACHE_FREE_BYTES * 2
                )
                with mock.patch(
                    "shutil.disk_usage", return_value=plenty_free, autospec=True
                ):
                    out = loader(2)
                self.assertEqual(out.shape, (2, 4, 64))
                # 3*4*64*4 = 3072 bytes > 1024 byte cap -> skipped writing to SSD.
                self.assertEqual(list(cache_dir.glob("*.npy")), [])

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

    def test_fadvise_warm_mmap_cache_properties_and_extract_meta(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            arr_path = root / "song.npy"
            np.save(arr_path, np.ones((4, 4, 4), dtype=np.float16))
            mm = np.load(arr_path, mmap_mode="r")

            # Missing posix_fadvise returns False cleanly.
            with mock.patch.object(dataset_cache.os, "posix_fadvise", None):
                self.assertFalse(dataset_cache.advise_file_willneed(arr_path))
                self.assertFalse(dataset_cache.advise_file_dontneed(arr_path))

            # OSError during posix_fadvise returns False cleanly.
            with mock.patch.object(
                dataset_cache.os,
                "posix_fadvise",
                side_effect=OSError("unsupported"),
                autospec=True,
            ):
                self.assertFalse(dataset_cache.advise_file_willneed(arr_path))

            # Non-memmap / empty / non-contiguous warm_mmap_array branches + MADV absent.
            dataset_cache.warm_mmap_array(np.ones((2, 2), dtype=np.float32))
            dataset_cache.warm_mmap_array(mm.T)
            with mock.patch.object(dataset_cache.mmap, "MADV_WILLNEED", None):
                dataset_cache.warm_mmap_array(mm)

            cache = dataset_cache.LazyMertBeatCache(max_songs=2)
            self.assertEqual(cache.max_songs, 2)
            cache.get_or_load("arr_plain", lambda: np.ones((2, 2), dtype=np.float32))
            cache.get_or_load("m1", lambda: np.load(arr_path, mmap_mode="r"))
            cache.prioritize_keys(["missing", "m1"])
            self.assertEqual(
                cache.active_filenames(), frozenset({str(arr_path.resolve())})
            )

            # extract_lazy_chart_meta and advise_charts_dontneed on eager memmap chart.
            chart = dataset_cache.DdclChart(
                song_key="b/m1",
                difficulty="hard",
                meter=8,
                beat_audio=mm,
                stream=np.zeros((4, 2), dtype=np.float32),
                slots=np.zeros((4, constants.N_SLOTS), dtype=np.float32),
                memlen=1,
            )
            self.assertEqual(chart.effective_timing_segments, ())
            meta_cache, key, ssd_p, src_p = dataset_cache.extract_lazy_chart_meta(chart)
            self.assertIsNone(meta_cache)
            self.assertEqual(key, "b/m1")
            self.assertEqual(ssd_p, arr_path)
            self.assertEqual(src_p, ())
            self.assertGreaterEqual(
                dataset_cache.advise_charts_dontneed([chart, chart]), 0
            )

            # Lazy chart with empty beat_audio and no loader returns empty array.
            empty_chart = dataset_cache.DdclChart(
                song_key="b/empty",
                difficulty="hard",
                meter=8,
                beat_audio=np.empty(0, dtype=np.float32),
                stream=np.zeros((1, 2), dtype=np.float32),
                slots=np.zeros((1, constants.N_SLOTS), dtype=np.float32),
                memlen=0,
            )
            self.assertEqual(empty_chart.beat_audio.size, 0)

    def test_ram_reader_cache_dir_and_eviction(self) -> None:
        # read_system_ram_gib missing / unreadable / valid / malformed lines.
        with mock.patch.object(
            pathlib.Path, "is_file", return_value=False, autospec=True
        ):
            self.assertIsNone(dataset_cache.read_system_ram_gib())
        with (
            mock.patch.object(
                pathlib.Path, "is_file", return_value=True, autospec=True
            ),
            mock.patch.object(
                pathlib.Path, "read_text", side_effect=OSError("bad"), autospec=True
            ),
        ):
            self.assertIsNone(dataset_cache.read_system_ram_gib())
        with (
            mock.patch.object(
                pathlib.Path, "is_file", return_value=True, autospec=True
            ),
            mock.patch.object(
                pathlib.Path,
                "read_text",
                return_value="SwapTotal: 1024 kB\nMemTotal: 16777216 kB\n",
                autospec=True,
            ),
        ):
            self.assertAlmostEqual(
                dataset_cache.read_system_ram_gib() or 0.0, 16.0, places=3
            )
        with (
            mock.patch.object(
                pathlib.Path, "is_file", return_value=True, autospec=True
            ),
            mock.patch.object(
                pathlib.Path, "read_text", return_value="MemTotal:\n", autospec=True
            ),
        ):
            self.assertIsNone(dataset_cache.read_system_ram_gib())

        # val_lazy_cache_cap(None) and effective_lazy_cache_size env/mid-RAM branches.
        self.assertEqual(dataset_cache.val_lazy_cache_cap(None), 64)
        self.assertEqual(
            dataset_cache.effective_lazy_cache_size(0, has_ssd_cache=False), 0
        )
        with mock.patch.dict(
            os.environ, {"STEPCOVNET_LAZY_MERT_MAX_SONGS": "12"}, clear=False
        ):
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(64, has_ssd_cache=True), 12
            )
        with (
            mock.patch.dict(
                os.environ, {"STEPCOVNET_LAZY_MERT_MAX_SONGS": ""}, clear=False
            ),
            mock.patch.object(
                datasets, "read_system_ram_gib", return_value=32.0, autospec=True
            ),
        ):
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    128, has_ssd_cache=True, n_ssl_streams=1
                ),
                128,
            )

        # resolve_beat_mert_cache_dir on non-posix, empty dir, and disk_usage OSError.
        with tempfile.TemporaryDirectory() as tmpdir:
            xdg = pathlib.Path(tmpdir)
            cache_dir = xdg / "stepcovnet" / "mert_beats_cache" / "v1"
            cache_dir.mkdir(parents=True)
            base_env = {
                "XDG_CACHE_HOME": str(xdg),
                "STEPCOVNET_BEAT_MERT_CACHE": "",
                "STEPCOVNET_WSL_EXT4_MERT_CACHE": "",
                "STEPCOVNET_BEAT_MERT_CACHE_DIR": "",
                "STEPCOVNET_EXT4_MERT_CACHE_DIR": "",
            }
            with mock.patch.dict(
                os.environ,
                {**base_env, "STEPCOVNET_BEAT_MERT_CACHE": "0"},
                clear=False,
            ):
                self.assertIsNone(dataset_cache.resolve_beat_mert_cache_dir())
            with (
                mock.patch.dict(os.environ, base_env, clear=False),
                mock.patch.object(dataset_cache.os, "name", "nt"),
            ):
                self.assertIsNone(dataset_cache.resolve_beat_mert_cache_dir())
            with (
                mock.patch.dict(os.environ, base_env, clear=False),
                mock.patch.object(
                    dataset_cache.features,
                    "is_windows_drvfs_path",
                    return_value=True,
                    autospec=True,
                ),
            ):
                self.assertIsNone(dataset_cache.resolve_beat_mert_cache_dir())
            with (
                mock.patch.dict(os.environ, base_env, clear=False),
                mock.patch.object(
                    dataset_cache.features,
                    "is_windows_drvfs_path",
                    return_value=False,
                    autospec=True,
                ),
                mock.patch(
                    "shutil.disk_usage", side_effect=OSError("no"), autospec=True
                ),
            ):
                self.assertIsNone(dataset_cache.resolve_beat_mert_cache_dir())

            # evict_beat_cache_for_space: enough space, OSError, skip hidden/protected/fresh,
            # stall stop, and freed target stop.
            enough = types.SimpleNamespace(
                free=dataset_cache.MIN_BEAT_CACHE_FREE_BYTES + 1024
            )
            with mock.patch("shutil.disk_usage", return_value=enough, autospec=True):
                self.assertEqual(
                    dataset_cache.evict_beat_cache_for_space(cache_dir, 10), 0
                )
            with mock.patch(
                "shutil.disk_usage", side_effect=OSError("e"), autospec=True
            ):
                self.assertEqual(
                    dataset_cache.evict_beat_cache_for_space(cache_dir, 10), 0
                )

            old_t = time.time() - 3600.0
            (cache_dir / ".hidden.npy").write_bytes(b"h")
            prot = cache_dir / "prot.npy"
            prot.write_bytes(b"p")
            f1 = cache_dir / "f1.npy"
            f2 = cache_dir / "f2.npy"
            f3 = cache_dir / "f3.npy"
            for idx, p in enumerate((f1, f2, f3)):
                p.write_bytes(b"x")
                os.utime(p, (old_t + idx, old_t + idx))
            fresh = cache_dir / "fresh.npy"
            fresh.write_bytes(b"f")

            low = types.SimpleNamespace(free=100)
            real_stat = pathlib.Path.stat

            def _fail_f1_stat(self: pathlib.Path, *a: object, **kw: object):
                if self.name == "f1.npy":
                    raise OSError("stat")
                return real_stat(self, *a, **kw)  # type: ignore[arg-type]

            with (
                mock.patch("shutil.disk_usage", return_value=low, autospec=True),
                mock.patch.object(
                    pathlib.Path, "stat", side_effect=_fail_f1_stat, autospec=True
                ),
            ):
                self.assertEqual(
                    dataset_cache.evict_beat_cache_for_space(
                        cache_dir, 10, protected_filenames=[str(prot)], max_evict=1
                    ),
                    1,
                )
            f2.write_bytes(b"x")
            os.utime(f2, (old_t + 1, old_t + 1))
            with mock.patch("shutil.disk_usage", return_value=low, autospec=True):
                evicted = dataset_cache.evict_beat_cache_for_space(
                    cache_dir, 10, protected_filenames=[str(prot)], max_evict=3
                )
            self.assertEqual(evicted, 2)
            self.assertTrue(prot.exists())
            self.assertTrue(fresh.exists())
            empty_dir = xdg / "empty_cache"
            empty_dir.mkdir()
            with mock.patch("shutil.disk_usage", return_value=low, autospec=True):
                self.assertEqual(
                    dataset_cache.evict_beat_cache_for_space(empty_dir, 10), 0
                )

            # Recreate and verify growing free space stops cleanly on reaching target.
            f1.write_bytes(b"x")
            os.utime(f1, (old_t, old_t))
            f2.write_bytes(b"x")
            os.utime(f2, (old_t + 1, old_t + 1))
            usages = [
                types.SimpleNamespace(free=100),
                types.SimpleNamespace(free=200),
                types.SimpleNamespace(
                    free=dataset_cache.MIN_BEAT_CACHE_FREE_BYTES + 100
                ),
            ]
            with mock.patch("shutil.disk_usage", side_effect=usages, autospec=True):
                self.assertEqual(
                    dataset_cache.evict_beat_cache_for_space(cache_dir, 10), 2
                )
            f1.write_bytes(b"x")
            os.utime(f1, (old_t, old_t))
            with mock.patch(
                "shutil.disk_usage",
                side_effect=[types.SimpleNamespace(free=100), OSError("gone")],
                autospec=True,
            ):
                self.assertEqual(
                    dataset_cache.evict_beat_cache_for_space(cache_dir, 10), 1
                )
            with (
                mock.patch("shutil.disk_usage", return_value=low, autospec=True),
                mock.patch.object(
                    pathlib.Path, "glob", side_effect=OSError("glob"), autospec=True
                ),
            ):
                self.assertEqual(
                    dataset_cache.evict_beat_cache_for_space(cache_dir, 10), 0
                )

    def test_lazy_song_loader_ssd_cache_hit_corrupt_and_write_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            audio = root / "song.ogg"
            audio.write_bytes(b"")
            missing = root / "missing.ogg"
            beat_times = np.array([0.0, 0.5, 1.0], dtype=np.float64)
            cache_dir = root / "ssd"
            self.assertIsNone(
                dataset_cache.beat_mert_cache_path(
                    cache_dir,
                    song_key="s",
                    mert_path=missing.with_suffix(".mert.npy"),
                    n_frames=4,
                    mert_cache_dtype="float32",
                    beat_times=beat_times,
                )
            )

            mert_path = audio.with_suffix(".mert.npy")
            np.save(mert_path, np.ones((20, 4), dtype=np.float32))
            high = types.SimpleNamespace(
                free=dataset_cache.MIN_BEAT_CACHE_FREE_BYTES + 1024 * 1024
            )

            # 1) Write SSD cache with keep_in_ram=True, then read back as cache hit.
            cache1 = dataset_cache.LazyMertBeatCache(max_songs=2)
            loader1 = dataset_cache.make_lazy_song_loader(
                cache=cache1,
                song_key="s_ram",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                mert_cache_suffix=".mert.npy",
                mert_cache_dtype="float32",
                beat_cache_dir=cache_dir,
                keep_in_ram=True,
            )
            _, _, ssd_path, _ = dataset_cache.extract_lazy_chart_meta(
                dataset_cache.DdclChart(
                    song_key="s_ram",
                    difficulty="hard",
                    meter=8,
                    beat_audio=np.empty(0, dtype=np.float32),
                    stream=np.zeros((2, 2), dtype=np.float32),
                    slots=np.zeros((2, constants.N_SLOTS), dtype=np.float32),
                    memlen=0,
                    _beat_audio_loader=loader1,
                )
            )
            with mock.patch("shutil.disk_usage", return_value=high, autospec=True):
                out1 = loader1(2)
            self.assertEqual(out1.shape, (2, 4, 4))
            assert ssd_path is not None and ssd_path.is_file()
            cache2 = dataset_cache.LazyMertBeatCache(max_songs=2)
            loader2 = dataset_cache.make_lazy_song_loader(
                cache=cache2,
                song_key="s_ram",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                mert_cache_suffix=".mert.npy",
                mert_cache_dtype="float32",
                beat_cache_dir=cache_dir,
                keep_in_ram=True,
            )
            out2 = loader2(2)
            self.assertEqual(out2.shape, (2, 4, 4))
            # Shape mismatch on SSD cache falls back cleanly to recompute.
            np.save(ssd_path, np.ones((2, 2, 4), dtype=np.float32))
            cache2b = dataset_cache.LazyMertBeatCache(max_songs=2)
            loader2b = dataset_cache.make_lazy_song_loader(
                cache=cache2b,
                song_key="s_ram",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                mert_cache_suffix=".mert.npy",
                mert_cache_dtype="float32",
                beat_cache_dir=cache_dir,
                keep_in_ram=True,
            )
            with mock.patch("shutil.disk_usage", return_value=high, autospec=True):
                self.assertEqual(loader2b(2).shape, (2, 4, 4))
            # Also cover float16 SSD write with keep_in_ram=False.
            cache2c = dataset_cache.LazyMertBeatCache(max_songs=2)
            loader2c = dataset_cache.make_lazy_song_loader(
                cache=cache2c,
                song_key="s_f16",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                mert_cache_suffix=".mert.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=cache_dir,
                keep_in_ram=False,
            )
            with mock.patch("shutil.disk_usage", return_value=high, autospec=True):
                self.assertEqual(loader2c(2).dtype, np.float16)
            # Re-read float16 SSD hit with keep_in_ram=False (memmap, no dontneed).
            loader2c_hit = dataset_cache.make_lazy_song_loader(
                cache=dataset_cache.LazyMertBeatCache(max_songs=2),
                song_key="s_f16",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                mert_cache_suffix=".mert.npy",
                mert_cache_dtype="float16",
                beat_cache_dir=cache_dir,
                keep_in_ram=False,
            )
            self.assertEqual(loader2c_hit(2).dtype, np.float16)
            # Object without _beat_audio_loader exercises AttributeError branch;
            # plain lambda without __defaults__ exercises defaults-empty branch;
            # wrapper with default arg pointing to loader1 exercises defaults branch.
            self.assertEqual(
                dataset_cache.extract_lazy_chart_meta(types.SimpleNamespace())[0],
                None,
            )
            self.assertEqual(
                dataset_cache.extract_lazy_chart_meta(
                    types.SimpleNamespace(
                        song_key="plain",
                        _beat_audio_loader=lambda: np.zeros((1,)),
                    )
                )[0],
                None,
            )

            def _wrapped_loader(inner=loader1) -> np.ndarray:
                return inner(2)

            self.assertIs(
                dataset_cache.extract_lazy_chart_meta(
                    types.SimpleNamespace(
                        song_key="wrap",
                        _beat_audio_loader=_wrapped_loader,
                    )
                )[0],
                cache1,
            )
            # Missing path inside advise_charts_dontneed exercises False branch.
            missing_loader = dataset_cache.make_lazy_song_loader(
                cache=cache1,
                song_key="s_miss",
                audio_key=str(missing),
                beat_times=beat_times,
                n_frames=4,
                mert_cache_suffix=".mert.npy",
                beat_cache_dir=cache_dir,
            )
            self.assertEqual(
                dataset_cache.advise_charts_dontneed(
                    [
                        types.SimpleNamespace(
                            song_key="miss",
                            _beat_audio_loader=missing_loader,
                        )
                    ]
                ),
                0,
            )
            # Non-memmap chart exercises advise_charts_dontneed skip path.
            self.assertEqual(
                dataset_cache.advise_charts_dontneed(
                    [types.SimpleNamespace(song_key="x", beat_audio=np.zeros((1,)))]
                ),
                0,
            )
            dataset_cache.warm_mmap_array(np.empty((0,), dtype=np.float32))
            mm_real = np.load(ssd_path, mmap_mode="r")
            orig_filename = mm_real.filename
            mm_real.filename = None
            try:
                dataset_cache.warm_mmap_array(mm_real)
            finally:
                mm_real.filename = orig_filename

            # 2) Write SSD cache with keep_in_ram=False (memmap load-back) + OSError fallback.
            ssd_path.unlink()
            real_load = np.load

            def _fail_mmap(p: object, *a: object, **kw: object):
                if kw.get("mmap_mode") == "r" and pathlib.Path(str(p)) == ssd_path:
                    raise OSError("mmap fail")
                return real_load(p, *a, **kw)  # type: ignore[arg-type]

            cache3 = dataset_cache.LazyMertBeatCache(max_songs=2)
            loader3 = dataset_cache.make_lazy_song_loader(
                cache=cache3,
                song_key="s_ram",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                mert_cache_suffix=".mert.npy",
                mert_cache_dtype="float32",
                beat_cache_dir=cache_dir,
                keep_in_ram=False,
            )
            with (
                mock.patch("shutil.disk_usage", return_value=high, autospec=True),
                mock.patch("numpy.load", side_effect=_fail_mmap, autospec=True),
            ):
                self.assertEqual(loader3(2).shape, (2, 4, 4))

            # 3) Corrupt existing SSD file falls back cleanly to recompute + mmap return.
            ssd_path.write_bytes(b"corrupt")
            cache4 = dataset_cache.LazyMertBeatCache(max_songs=2)
            loader4 = dataset_cache.make_lazy_song_loader(
                cache=cache4,
                song_key="s_ram",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                mert_cache_suffix=".mert.npy",
                mert_cache_dtype="float32",
                beat_cache_dir=cache_dir,
                keep_in_ram=False,
            )
            with mock.patch("shutil.disk_usage", return_value=high, autospec=True):
                self.assertEqual(loader4(2).shape, (2, 4, 4))

            # 4) Write failure (OSError on tmp_path.open) unlinks safely and returns tensor.
            ssd_path.unlink()
            cache5 = dataset_cache.LazyMertBeatCache(max_songs=2)
            loader5 = dataset_cache.make_lazy_song_loader(
                cache=cache5,
                song_key="s_wfail",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                mert_cache_suffix=".mert.npy",
                mert_cache_dtype="float32",
                beat_cache_dir=cache_dir,
                keep_in_ram=False,
            )
            real_open = pathlib.Path.open

            def _fail_tmp_open(self: pathlib.Path, *a: object, **kw: object):
                if ".tmp.npy" in self.name:
                    raise OSError("disk full")
                return real_open(self, *a, **kw)  # type: ignore[arg-type]

            with (
                mock.patch("shutil.disk_usage", return_value=high, autospec=True),
                mock.patch.object(
                    pathlib.Path, "open", side_effect=_fail_tmp_open, autospec=True
                ),
            ):
                self.assertEqual(loader5(2).shape, (2, 4, 4))

            # 5) mkdir OSError (before tmp_path assigned) returns tensor cleanly.
            cache6 = dataset_cache.LazyMertBeatCache(max_songs=2)
            loader6 = dataset_cache.make_lazy_song_loader(
                cache=cache6,
                song_key="s_mkfail",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                mert_cache_suffix=".mert.npy",
                mert_cache_dtype="float32",
                beat_cache_dir=cache_dir,
                keep_in_ram=False,
            )
            with mock.patch.object(
                pathlib.Path, "mkdir", side_effect=OSError("ro"), autospec=True
            ):
                self.assertEqual(loader6(2).shape, (2, 4, 4))

            # 6) Corrupt SSD cache + keep_in_ram=False + float32 also tests load fallback.
            # (Already hit above; now hit keep_in_ram=True with float16 SSD write skip.)
            cache7 = dataset_cache.LazyMertBeatCache(max_songs=2)
            with mock.patch.object(
                dataset_cache,
                "resolve_beat_mert_cache_dir",
                return_value=None,
                autospec=True,
            ):
                loader7 = dataset_cache.make_lazy_song_loader(
                    cache=cache7,
                    song_key="s_f16_ram",
                    audio_key=str(audio),
                    beat_times=beat_times,
                    n_frames=4,
                    mert_cache_suffix=".mert.npy",
                    mert_cache_dtype="float16",
                    beat_cache_dir=None,
                    keep_in_ram=True,
                )
            self.assertEqual(loader7(2).dtype, np.float16)

            # load_transient_features_array valid, missing, and bad-shape paths.
            with pytest.raises(FileNotFoundError):
                dataset_cache.load_transient_features_array(audio, ".tr.npy")
            tr_path = audio.with_suffix(".tr.npy")
            np.save(
                tr_path,
                np.ones((3, constants.TRANSIENT_FRAMES_PER_BEAT, 4), dtype=np.float32),
            )
            assert dataset_cache.load_transient_features_array(
                audio, ".tr.npy", expected_dim=4
            ).shape == (3, constants.TRANSIENT_FRAMES_PER_BEAT, 4)
            with pytest.raises(ValueError, match="expected shape"):
                dataset_cache.load_transient_features_array(
                    audio, ".tr.npy", expected_dim=8
                )
            bad_tr = audio.with_suffix(".bad_tr.npy")
            np.save(bad_tr, np.ones((3, 2, 4), dtype=np.float32))
            with pytest.raises(ValueError, match="expected shape"):
                dataset_cache.load_transient_features_array(
                    audio, ".bad_tr.npy", expected_dim=None
                )

    def test_list_split_sources_remaining_cap_and_empty_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            from stepcovnet.dataset_prep import constants as prep_constants
            from stepcovnet.dataset_prep import training_index
            from stepcovnet.slot48 import dataset_config

            def _write_idx(name: str, entries: list) -> pathlib.Path:
                n_train = len([e for e in entries if e.split == "train"])
                n_val = len([e for e in entries if e.split == "val"])
                counts = training_index.TrainingIndexCounts(
                    songs={"train": n_train, "val": n_val},
                    rows={"train": n_train, "val": n_val},
                )
                idx = training_index.TrainingIndex(
                    schema_version=prep_constants.SCHEMA_VERSION,
                    output_dir=str(root),
                    split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
                    split_seed=0,
                    val_fraction=0.5,
                    created_at="2026-01-01T00:00:00Z",
                    counts=counts,
                    entries=entries,
                )
                return training_index.save_training_index(idx, root / name)

            e_val = training_index.TrainingIndexEntry(
                split="val",
                normalized_bundle="b",
                normalized_id="sv",
                chart_index=0,
                output_relpath="b/sv",
                difficulty="hard",
                meter=8,
                num_steps=10,
                audio_relpath="b/sv/sv.ogg",
                chart_relpath="b/sv/sv.chart.json",
            )
            e1 = training_index.TrainingIndexEntry(
                split="train",
                normalized_bundle="b",
                normalized_id="s1",
                chart_index=0,
                output_relpath="b/s1",
                difficulty="hard",
                meter=8,
                num_steps=10,
                audio_relpath="b/s1/s1.ogg",
                chart_relpath="b/s1/s1.chart.json",
            )
            e2 = training_index.TrainingIndexEntry(
                split="train",
                normalized_bundle="b",
                normalized_id="s2",
                chart_index=0,
                output_relpath="b/s2",
                difficulty="hard",
                meter=8,
                num_steps=10,
                audio_relpath="b/s2/s2.ogg",
                chart_relpath="b/s2/s2.chart.json",
            )
            p_empty_train = _write_idx("only_val.json", [e_val])
            p1 = _write_idx("p1.json", [e1])
            p2 = _write_idx("p2.json", [e2])

            cfg_cap = dataset_config.DdclDatasetConfig(
                training_index_path=str(p_empty_train),
                data_root=str(root),
                extra_sources=[[str(p1), str(root)], [str(p2), ""]],
                max_train_songs=1,
            )
            sources = dataset_cache.list_split_sources(cfg_cap, "train")
            self.assertEqual(len(sources), 1)
            self.assertEqual(sources[0][1][0].normalized_id, "s1")

            cfg_uncapped = dataset_config.DdclDatasetConfig(
                training_index_path=str(p1),
                data_root=str(root),
                extra_sources=[[str(p2), str(root)]],
                max_train_songs=-1,
            )
            self.assertEqual(
                len(dataset_cache.list_split_sources(cfg_uncapped, "train")), 2
            )
            self.assertEqual(
                len(dataset_cache.list_split_entries(cfg_uncapped, "train")), 1
            )
            with self.assertRaises(ValueError):
                dataset_cache.list_split_entries(cfg_uncapped, "val")

            cfg_none = dataset_config.DdclDatasetConfig(
                training_index_path=str(p1),
                data_root=str(root),
                extra_sources=[[str(p2), str(root)]],
            )
            with self.assertRaises(ValueError):
                dataset_cache.list_split_sources(cfg_none, "val")

    def test_lazy_transient_cache_budget_eviction_and_ddcl_chart_semantics(
        self,
    ) -> None:
        # 1) max_bytes and min_avail_ram_bytes eviction + memmap zero-byte accounting.
        arr_a = np.ones((4, 4, 4), dtype=np.float32)  # 256 bytes
        arr_b = np.full((4, 4, 4), 2.0, dtype=np.float32)  # 256 bytes
        arr_big = np.full((8, 4, 4), 3.0, dtype=np.float32)  # 512 bytes
        byte_cache = dataset_cache.LazyMertBeatCache(max_songs=10, max_bytes=300)
        byte_cache.get_or_load("a", lambda: arr_a.copy())
        self.assertEqual(byte_cache.cached_bytes, arr_a.nbytes)
        byte_cache.get_or_load("b", lambda: arr_b.copy())
        self.assertEqual(byte_cache.cached_song_count, 1)
        self.assertFalse(byte_cache.contains("a"))
        self.assertTrue(byte_cache.contains("b"))
        # Single active entry is kept even when larger than max_bytes.
        byte_cache.get_or_load("big", lambda: arr_big.copy())
        self.assertEqual(byte_cache.cached_song_count, 1)
        self.assertTrue(byte_cache.contains("big"))
        byte_cache.clear()
        self.assertEqual(byte_cache.cached_bytes, 0)

        avail_seq = iter([100, 1000, None])
        ram_cache = dataset_cache.LazyMertBeatCache(
            max_songs=10, min_avail_ram_bytes=500
        )
        with mock.patch.object(
            datasets,
            "read_available_ram_bytes",
            side_effect=lambda: next(avail_seq),
            autospec=True,
        ):
            ram_cache.get_or_load("s1", lambda: arr_a.copy())
            ram_cache.get_or_load("s2", lambda: arr_b.copy())
            self.assertEqual(ram_cache.cached_song_count, 1)
            self.assertTrue(ram_cache.contains("s2"))
            ram_cache.get_or_load("s3", lambda: arr_a.copy())
            self.assertEqual(ram_cache.cached_song_count, 2)

        # 1b) weakref proof that evicted anonymous arrays are released BEFORE re-polling RAM.
        import gc
        import weakref

        arr_holder: list[np.ndarray] = [
            np.full((4, 4, 4), 5.0, dtype=np.float32),
            np.full((4, 4, 4), 6.0, dtype=np.float32),
        ]

        # Track a weakref-able wrapper? numpy ndarrays aren't directly weakref-able, so wrap a sentinel array subclass.
        class _TrackArr(np.ndarray):
            pass

        w_first: weakref.ref[_TrackArr] | None = None

        def _make_track(val: float) -> _TrackArr:
            nonlocal w_first
            a = np.full((4, 4, 4), val, dtype=np.float32).view(_TrackArr)
            if w_first is None:
                w_first = weakref.ref(a)
            return a

        poll_alive: list[bool] = []
        evicted_once = False
        wr_cache = dataset_cache.LazyMertBeatCache(
            max_songs=10, min_avail_ram_bytes=500
        )

        def _poll_check_2() -> int:
            nonlocal evicted_once
            gc.collect()
            if not evicted_once and wr_cache.cached_song_count == 3:
                evicted_once = True
                return 100
            if evicted_once and not poll_alive:
                assert w_first is not None
                poll_alive.append(w_first() is not None)
            return 1000

        with mock.patch.object(
            datasets,
            "read_available_ram_bytes",
            side_effect=_poll_check_2,
            autospec=True,
        ):
            wr_cache.get_or_load("w1", lambda: _make_track(1.0))
            wr_cache.get_or_load("w2", lambda: _make_track(2.0))
            wr_cache.get_or_load("w3", lambda: _make_track(3.0))
        self.assertEqual(poll_alive, [False])
        del arr_holder

        # 1c) memmap eviction paths in max_songs, max_bytes, and min_avail_ram_bytes loops.
        with tempfile.TemporaryDirectory() as tmpdir:
            mm_path = pathlib.Path(tmpdir) / "mm.npy"
            np.save(mm_path, arr_a)
            mm_cache = dataset_cache.LazyMertBeatCache(max_songs=1)
            mm_cache.get_or_load("m1", lambda: np.load(mm_path, mmap_mode="r"))
            self.assertEqual(mm_cache.cached_bytes, 0)
            mm_cache.get_or_load("m2", lambda: arr_a.copy())
            self.assertEqual(mm_cache.cached_song_count, 1)
            mm_byte_cache = dataset_cache.LazyMertBeatCache(max_songs=10, max_bytes=16)
            mm_byte_cache.get_or_load("mb1", lambda: np.load(mm_path, mmap_mode="r"))
            mm_byte_cache.get_or_load("mb2", lambda: arr_a.copy())
            self.assertEqual(mm_byte_cache.cached_song_count, 1)
            mm_ram_cache = dataset_cache.LazyMertBeatCache(
                max_songs=10, min_avail_ram_bytes=500
            )
            mm_avail = iter([100, 1000])
            with mock.patch.object(
                datasets,
                "read_available_ram_bytes",
                side_effect=lambda: next(mm_avail),
                autospec=True,
            ):
                mm_ram_cache.get_or_load("mr1", lambda: np.load(mm_path, mmap_mode="r"))
                mm_ram_cache.get_or_load("mr2", lambda: arr_a.copy())
                self.assertEqual(mm_ram_cache.cached_song_count, 1)

        # 2) read_available_ram_bytes branches.
        real_is_file = pathlib.Path.is_file
        real_read_text = pathlib.Path.read_text
        with mock.patch.object(
            pathlib.Path,
            "is_file",
            autospec=True,
            side_effect=lambda p: (
                False if str(p) == "/proc/meminfo" else real_is_file(p)
            ),
        ):
            self.assertIsNone(dataset_cache.read_available_ram_bytes())
        with (
            mock.patch.object(
                pathlib.Path,
                "is_file",
                autospec=True,
                side_effect=lambda p: (
                    True if str(p) == "/proc/meminfo" else real_is_file(p)
                ),
            ),
            mock.patch.object(
                pathlib.Path,
                "read_text",
                autospec=True,
                side_effect=lambda p, **kw: (
                    "MemTotal: 16000000 kB\nMemAvailable: 8192 kB\n"
                    if str(p) == "/proc/meminfo"
                    else real_read_text(p, **kw)
                ),
            ),
        ):
            self.assertEqual(dataset_cache.read_available_ram_bytes(), 8192 * 1024)
        with (
            mock.patch.object(
                pathlib.Path,
                "is_file",
                autospec=True,
                side_effect=lambda p: (
                    True if str(p) == "/proc/meminfo" else real_is_file(p)
                ),
            ),
            mock.patch.object(
                pathlib.Path,
                "read_text",
                autospec=True,
                side_effect=lambda p, **kw: (
                    "MemTotal: 16000000 kB\nMemAvailable:\n"
                    if str(p) == "/proc/meminfo"
                    else real_read_text(p, **kw)
                ),
            ),
        ):
            self.assertIsNone(dataset_cache.read_available_ram_bytes())
        with (
            mock.patch.object(
                pathlib.Path,
                "is_file",
                autospec=True,
                side_effect=lambda p: (
                    True if str(p) == "/proc/meminfo" else real_is_file(p)
                ),
            ),
            mock.patch.object(
                pathlib.Path,
                "read_text",
                autospec=True,
                side_effect=OSError("proc denied"),
            ),
        ):
            self.assertIsNone(dataset_cache.read_available_ram_bytes())

        # 3) resolve_transient_lazy_cache_budget branches.
        with mock.patch.object(
            datasets, "read_system_ram_gib", return_value=None, autospec=True
        ):
            self.assertEqual(
                dataset_cache.resolve_transient_lazy_cache_budget(32, split="train"),
                (32, 512 * 1024 * 1024, None),
            )
        with mock.patch.object(
            datasets, "read_system_ram_gib", return_value=15.0, autospec=True
        ):
            self.assertEqual(
                dataset_cache.resolve_transient_lazy_cache_budget(512, split="train"),
                (8, 128 * 1024 * 1024, 2 * 1024 * 1024 * 1024),
            )
            self.assertEqual(
                dataset_cache.resolve_transient_lazy_cache_budget(512, split="val"),
                (2, 128 * 1024 * 1024, 2 * 1024 * 1024 * 1024),
            )
        with mock.patch.object(
            datasets, "read_system_ram_gib", return_value=32.0, autospec=True
        ):
            self.assertEqual(
                dataset_cache.resolve_transient_lazy_cache_budget(512, split="train"),
                (128, 512 * 1024 * 1024, 4 * 1024 * 1024 * 1024),
            )
            self.assertEqual(
                dataset_cache.resolve_transient_lazy_cache_budget(512, split="val"),
                (8, 512 * 1024 * 1024, 4 * 1024 * 1024 * 1024),
            )
        with mock.patch.object(
            datasets, "read_system_ram_gib", return_value=40.0, autospec=True
        ):
            self.assertEqual(
                dataset_cache.resolve_transient_lazy_cache_budget(512, split="train"),
                (256, 1024 * 1024 * 1024, 6 * 1024 * 1024 * 1024),
            )
            self.assertEqual(
                dataset_cache.resolve_transient_lazy_cache_budget(512, split="val"),
                (512, 2560 * 1024 * 1024, 6 * 1024 * 1024 * 1024),
            )
        with mock.patch.object(
            datasets, "read_system_ram_gib", return_value=52.0, autospec=True
        ):
            self.assertEqual(
                dataset_cache.resolve_transient_lazy_cache_budget(512, split="train"),
                (256, 1024 * 1024 * 1024, 6 * 1024 * 1024 * 1024),
            )
            self.assertEqual(
                dataset_cache.resolve_transient_lazy_cache_budget(512, split="val"),
                (512, 2560 * 1024 * 1024, 6 * 1024 * 1024 * 1024),
            )
            with mock.patch.dict(
                os.environ, {"STEPCOVNET_LAZY_MERT_MAX_SONGS": "5"}, clear=False
            ):
                self.assertEqual(
                    dataset_cache.resolve_transient_lazy_cache_budget(
                        512, split="train"
                    ),
                    (5, 1024 * 1024 * 1024, 6 * 1024 * 1024 * 1024),
                )
                self.assertEqual(
                    dataset_cache.resolve_transient_lazy_cache_budget(512, split="val"),
                    (5, 2560 * 1024 * 1024, 6 * 1024 * 1024 * 1024),
                )

        # 4) DdclChart lazy transient, explicit None, override, replace, and helpers.
        calls = 0
        expected_tr = np.full((3, 24, 4), 7.0, dtype=np.float16)

        def _tr_loader() -> np.ndarray:
            nonlocal calls
            calls += 1
            return expected_tr

        lazy_chart = dataset_cache.DdclChart(
            song_key="b/s1",
            difficulty="hard",
            meter=8,
            beat_audio=np.ones((3, 24, 4), dtype=np.float16),
            stream=np.full((3, 2), 120.0, dtype=np.float32),
            slots=np.zeros((3, 48), dtype=np.float32),
            memlen=0,
            transient_features=np.empty((0, 0, 0), dtype=np.float16),
            _transient_loader=_tr_loader,
        )
        self.assertTrue(lazy_chart.has_transient_features)
        self.assertTrue(dataset_cache.is_lazy_transient_chart(lazy_chart))
        self.assertFalse(dataset_cache.is_lazy_transient_chart(object()))
        self.assertEqual(calls, 0)
        # Explicit replace(..., transient_features=None) must NOT call loader.
        cleared = dataclasses.replace(lazy_chart, transient_features=None)
        self.assertIsNone(cleared.transient_features)
        self.assertIsNone(object.__getattribute__(cleared, "_transient_loader"))
        self.assertFalse(cleared.has_transient_features)
        self.assertEqual(calls, 0)
        # Explicit non-empty override must NOT call loader.
        override = np.full((3, 24, 4), 9.0, dtype=np.float16)
        overridden = dataclasses.replace(lazy_chart, transient_features=override)
        self.assertIs(overridden.transient_features, override)
        self.assertIsNone(object.__getattribute__(overridden, "_transient_loader"))
        self.assertTrue(overridden.has_transient_features)
        self.assertEqual(calls, 0)
        # Direct setattr clears loader cleanly.
        direct_chart = dataclasses.replace(
            lazy_chart, transient_features=np.empty((0, 0, 0), dtype=np.float16)
        )
        direct_chart._transient_loader = _tr_loader
        direct_chart.transient_features = None
        self.assertIsNone(direct_chart.transient_features)
        self.assertEqual(calls, 0)
        # Empty array with no loader returns empty and has_transient_features == False.
        empty_eager = dataset_cache.DdclChart(
            song_key="b/s2",
            difficulty="hard",
            meter=8,
            beat_audio=np.ones((0, 24, 4), dtype=np.float16),
            stream=np.zeros((0, 2), dtype=np.float32),
            slots=np.zeros((0, 48), dtype=np.float32),
            memlen=0,
            transient_features=np.empty((0, 24, 4), dtype=np.float16),
        )
        self.assertFalse(empty_eager.has_transient_features)
        self.assertFalse(dataset_cache.is_lazy_transient_chart(empty_eager))
        self.assertEqual(empty_eager.transient_features.shape, (0, 24, 4))
        # Normal access materializes via loader.
        np.testing.assert_array_equal(lazy_chart.transient_features, expected_tr)
        self.assertEqual(calls, 1)
        # extract_lazy_transient_meta on non-chart and plain callable without meta.
        self.assertEqual(
            dataset_cache.extract_lazy_transient_meta(object()), (None, "", ())
        )
        self.assertEqual(
            dataset_cache.extract_lazy_transient_meta(lazy_chart),
            (None, "b/s1", ()),
        )

        # 5) validate_transient_features_array and make_lazy_transient_loader.
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            audio = root / "song.ogg"
            audio.write_bytes(b"")
            with pytest.raises(FileNotFoundError):
                dataset_cache.validate_transient_features_array(audio, ".tr.npy")
            tr1 = root / "song.tr.npy"
            tr2 = root / "song.st.npy"
            a1 = np.arange(2 * 24 * 4, dtype=np.float16).reshape(2, 24, 4)
            a2 = np.arange(1 * 24 * 2, dtype=np.float32).reshape(1, 24, 2) + 10.0
            np.save(tr1, a1)
            np.save(tr2, a2)
            p_val, shape_val, dtype_val = (
                dataset_cache.validate_transient_features_array(
                    audio, ".tr.npy", expected_dim=4
                )
            )
            self.assertEqual(p_val, tr1)
            self.assertEqual(shape_val, (2, 24, 4))
            self.assertEqual(dtype_val, np.float16)
            with pytest.raises(ValueError, match="expected shape"):
                dataset_cache.validate_transient_features_array(
                    audio, ".tr.npy", expected_dim=8
                )

            tr_cache = dataset_cache.LazyMertBeatCache(max_songs=2)
            with mock.patch.object(
                dataset_cache, "advise_file_dontneed", autospec=True
            ) as spy_dn:
                # Single-stream slice (memmap copy)
                single_fn = dataset_cache.make_lazy_transient_loader(
                    cache=tr_cache,
                    song_key="s_slice",
                    sidecar_paths=(tr1,),
                    max_group_beats=2,
                    base_dtype=np.float16,
                )
                out_slice = single_fn(2)
                self.assertFalse(isinstance(out_slice, np.memmap))
                np.testing.assert_array_equal(out_slice, a1)
                # Single-stream pad (already non-memmap from concatenate)
                pad_fn = dataset_cache.make_lazy_transient_loader(
                    cache=tr_cache,
                    song_key="s_pad",
                    sidecar_paths=(tr1,),
                    max_group_beats=4,
                    base_dtype=np.float16,
                )
                out_pad = pad_fn(4)
                np.testing.assert_array_equal(
                    out_pad, dataset_cache.slice_or_pad_transient(a1, 4)
                )
                # Multi-stream concat with mixed dtype & zero-pad on second stream
                multi_fn = dataset_cache.make_lazy_transient_loader(
                    cache=tr_cache,
                    song_key="s_multi",
                    sidecar_paths=(tr1, tr2),
                    max_group_beats=3,
                    base_dtype=np.float16,
                )
                out_multi = multi_fn(3)
                expected_multi = np.concatenate(
                    [
                        dataset_cache.slice_or_pad_transient(a1, 3),
                        dataset_cache.slice_or_pad_transient(a2, 3).astype(np.float16),
                    ],
                    axis=-1,
                )
                self.assertEqual(out_multi.dtype, np.float16)
                np.testing.assert_array_equal(out_multi, expected_multi)
                self.assertGreaterEqual(spy_dn.call_count, 4)
                # 0-beat short-circuit never invokes cache/full-song load (with and without tail).
                zero_cache = dataset_cache.LazyMertBeatCache(max_songs=1)
                zero_with_tail = dataset_cache.make_lazy_transient_loader(
                    cache=zero_cache,
                    song_key="s_zero_tail",
                    sidecar_paths=(tr1, tr2),
                    max_group_beats=3,
                    base_dtype=np.float16,
                    output_shape_tail=(24, 6),
                )
                z1 = zero_with_tail(0)
                self.assertEqual(z1.shape, (0, 24, 6))
                self.assertFalse(z1.flags.writeable)
                self.assertEqual(zero_cache.cached_song_count, 0)
                zero_no_tail = dataset_cache.make_lazy_transient_loader(
                    cache=zero_cache,
                    song_key="s_zero_notail",
                    sidecar_paths=(tr1, tr2),
                    max_group_beats=3,
                    base_dtype=np.float16,
                )
                z2 = zero_no_tail(0)
                self.assertEqual(z2.shape, (0, 24, 6))
                self.assertFalse(z2.flags.writeable)
                self.assertEqual(zero_cache.cached_song_count, 0)

            # extract_lazy_transient_meta via __defaults__ closure
            def _wrapped(_fn=single_fn) -> np.ndarray:
                return _fn(2)

            wrapped_chart = dataclasses.replace(
                empty_eager,
                transient_features=np.empty((0, 0, 0), dtype=np.float16),
            )
            wrapped_chart._transient_loader = _wrapped
            meta_cache, meta_key, meta_paths = (
                dataset_cache.extract_lazy_transient_meta(wrapped_chart)
            )
            self.assertIs(meta_cache, tr_cache)
            self.assertEqual(meta_key, "s_slice")
            self.assertEqual(meta_paths, (tr1,))
