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
                98,
            )
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    320, has_ssd_cache=True, n_ssl_streams=3
                ),
                98,
            )
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    384, has_ssd_cache=False, n_ssl_streams=2
                ),
                147,
            )
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    512, has_ssd_cache=True, n_ssl_streams=3, split="val"
                ),
                320,
            )
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    256, has_ssd_cache=False, n_ssl_streams=3, split="val"
                ),
                72,
            )
            # Single-SSL val without SSD on >=48 GiB must also cap at val_lazy_cache_cap (72).
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    512, has_ssd_cache=False, n_ssl_streams=1, split="val"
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
                49,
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
                128,
            )
            self.assertEqual(
                dataset_cache.effective_lazy_cache_size(
                    256, has_ssd_cache=False, n_ssl_streams=3, split="val"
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
            self.assertTrue(dataset_cache.should_materialize_lazy_ssl_in_ram("val"))
            self.assertFalse(dataset_cache.should_materialize_lazy_ssl_in_ram("other"))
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
            datasets, "read_system_ram_gib", return_value=44.0, autospec=True
        ):
            self.assertTrue(dataset_cache.should_materialize_lazy_ssl_in_ram("train"))
            self.assertFalse(dataset_cache.should_materialize_lazy_ssl_in_ram("val"))
        with mock.patch.object(
            datasets, "read_system_ram_gib", return_value=None, autospec=True
        ):
            self.assertFalse(dataset_cache.should_materialize_lazy_ssl_in_ram("train"))
            self.assertFalse(dataset_cache.should_materialize_lazy_ssl_in_ram("val"))
        with mock.patch.object(
            datasets, "_read_system_ram_gib", return_value=15.0, autospec=True
        ):
            self.assertFalse(dataset_cache.should_materialize_lazy_ssl_in_ram("train"))
            self.assertFalse(dataset_cache.should_materialize_lazy_ssl_in_ram("val"))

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

    def test_split_isolated_val_beat_cache_dir_and_explicit_max_cache_bytes(
        self,
    ) -> None:
        """Val SSD beat caches live in <base>/val with their own budget so train cannot starve val."""
        import shutil

        from stepcovnet.core import disk_cache

        disk_cache.reset_dir_size_tracker()
        with tempfile.TemporaryDirectory() as tmpdir:
            base = pathlib.Path(tmpdir) / "stepcovnet" / "mert_beats_cache" / "v1"
            val_dir = base / "val"
            val_dir.mkdir(parents=True)
            stale_val = val_dir / "old_val.npy"
            stale_val.write_bytes(b"x" * 4096)
            old_ts = 1_000_000.0
            os.utime(stale_val, (old_ts, old_ts))

            # None base_dir still returns split-appropriate byte caps.
            with mock.patch.dict(
                os.environ,
                {
                    dataset_cache.BEAT_CACHE_MAX_GIB_ENV_VAR: "40",
                    dataset_cache.VAL_BEAT_CACHE_MAX_GIB_ENV_VAR: "12",
                },
                clear=False,
            ):
                tr_none, tr_cap = dataset_cache.resolve_split_beat_cache_dir(
                    None, "train"
                )
                va_none, va_cap = dataset_cache.resolve_split_beat_cache_dir(
                    None, "val"
                )
                self.assertIsNone(tr_none)
                self.assertIsNone(va_none)
                self.assertEqual(tr_cap, int(40 * (1024**3)))
                self.assertEqual(va_cap, int(12 * (1024**3)))

                tr_dir, _ = dataset_cache.resolve_split_beat_cache_dir(base, "train")
                va_dir, _ = dataset_cache.resolve_split_beat_cache_dir(base, "val")
                self.assertEqual(tr_dir, base)
                self.assertEqual(va_dir, val_dir)

            # Tiny val cap prunes stale val files while leaving train dir untouched.
            train_file = base / "train_song.npy"
            train_file.write_bytes(b"y" * 4096)
            os.utime(train_file, (old_ts, old_ts))
            with mock.patch.dict(
                os.environ,
                {dataset_cache.VAL_BEAT_CACHE_MAX_GIB_ENV_VAR: "0.000000001"},
                clear=False,
            ):
                va_dir2, _ = dataset_cache.resolve_split_beat_cache_dir(base, "val")
                self.assertEqual(va_dir2, val_dir)
            self.assertFalse(stale_val.exists())
            self.assertTrue(train_file.exists())

            # resolve_beat_mert_cache_dir keeps populated val-only cache below disk floor.
            train_file.unlink()
            (val_dir / "keep_val.npy").write_bytes(b"z" * 128)
            low_disk = shutil._ntuple_diskusage(100, 99, 1)
            with (
                mock.patch.dict(
                    os.environ,
                    {"XDG_CACHE_HOME": tmpdir},
                    clear=False,
                ),
                mock.patch("shutil.disk_usage", return_value=low_disk, autospec=True),
            ):
                self.assertEqual(dataset_cache.resolve_beat_mert_cache_dir(), base)

            # Explicit max_cache_bytes=1 skips SSD write cleanly in make_lazy_song_loader.
            audio = pathlib.Path(tmpdir) / "song.ogg"
            audio.write_bytes(b"")
            np.save(audio.with_suffix(".mert.npy"), np.ones((20, 4), dtype=np.float32))
            beat_times = np.linspace(0.0, 2.0, 3, dtype=np.float64)
            high_disk = shutil._ntuple_diskusage(
                100 * (1024**3), 10 * (1024**3), 90 * (1024**3)
            )
            loader = dataset_cache.make_lazy_song_loader(
                cache=dataset_cache.LazyMertBeatCache(max_songs=2),
                song_key="s_cap",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                mert_cache_suffix=".mert.npy",
                mert_cache_dtype="float32",
                beat_cache_dir=val_dir,
                max_cache_bytes=1,
            )
            with mock.patch("shutil.disk_usage", return_value=high_disk, autospec=True):
                arr = loader(2)
            self.assertEqual(arr.shape, (2, 4, 4))
            self.assertEqual(list(val_dir.glob("s_cap_*.npy")), [])

            # Missing val dir + case-insensitive "VAL" + write-succeeds max_cache_bytes.
            fresh_base = pathlib.Path(tmpdir) / "fresh_cache"
            fresh_base.mkdir()
            va_missing, _ = dataset_cache.resolve_split_beat_cache_dir(
                fresh_base, "VAL"
            )
            self.assertEqual(va_missing, fresh_base / "val")
            loader_ok = dataset_cache.make_lazy_song_loader(
                cache=dataset_cache.LazyMertBeatCache(max_songs=2),
                song_key="s_ok",
                audio_key=str(audio),
                beat_times=beat_times,
                n_frames=4,
                mert_cache_suffix=".mert.npy",
                mert_cache_dtype="float32",
                beat_cache_dir=val_dir,
                max_cache_bytes=1024**3,
            )
            with mock.patch("shutil.disk_usage", return_value=high_disk, autospec=True):
                arr_ok = loader_ok(2)
            self.assertEqual(arr_ok.shape, (2, 4, 4))
            self.assertTrue(len(list(val_dir.glob("s_ok_*.npy"))) == 1)

            # LazyMertBeatCache(max_anon_songs=2) caps anonymous arrays while retaining memmaps.
            mm_path = pathlib.Path(tmpdir) / "mm.npy"
            np.save(mm_path, np.ones((2, 4), dtype=np.float32))
            lru = dataset_cache.LazyMertBeatCache(max_songs=6, max_anon_songs=2)
            lru.get_or_load(
                "mm1", lambda: np.load(mm_path, mmap_mode="r", allow_pickle=False)
            )
            lru.get_or_load("anon1", lambda: np.zeros((2, 4), dtype=np.float32))
            lru.get_or_load("anon2", lambda: np.zeros((2, 4), dtype=np.float32))
            lru.get_or_load("anon3", lambda: np.zeros((2, 4), dtype=np.float32))
            self.assertTrue(lru.contains("mm1"))
            self.assertFalse(lru.contains("anon1"))
            self.assertTrue(lru.contains("anon2"))
            self.assertTrue(lru.contains("anon3"))

            with mock.patch.object(
                datasets, "read_system_ram_gib", return_value=53.0, autospec=True
            ):
                self.assertIsNone(dataset_cache.resolve_val_anon_cache_cap("train"))
                self.assertIsNone(dataset_cache.resolve_val_anon_cache_cap("val"))
                val_bytes = dataset_cache.resolve_val_anon_cache_bytes("val")
                self.assertIsNotNone(val_bytes)
                assert val_bytes is not None
                self.assertAlmostEqual(
                    val_bytes / float(1024**3), 53.0 * 0.38, places=2
                )
                self.assertIsNone(dataset_cache.resolve_val_anon_cache_bytes("train"))
                self.assertEqual(
                    dataset_cache.effective_lazy_cache_size(
                        512, has_ssd_cache=True, n_ssl_streams=1, split="val"
                    ),
                    320,
                )
            with mock.patch.object(
                datasets, "read_system_ram_gib", return_value=44.0, autospec=True
            ):
                self.assertIsNone(dataset_cache.resolve_val_anon_cache_bytes("val"))
                self.assertEqual(dataset_cache.resolve_val_anon_cache_cap("val"), 32)
            with mock.patch.object(
                datasets, "read_system_ram_gib", return_value=100.0, autospec=True
            ):
                cap_hi = dataset_cache.resolve_val_anon_cache_bytes("val")
                self.assertEqual(cap_hi, int(30.0 * float(1024**3)))

            # LazyMertBeatCache(max_anon_bytes=...) enforces byte cap, oversized-entry
            # guard, zero-byte cap, and concurrent atomic reservation handoff.
            lru_b = dataset_cache.LazyMertBeatCache(max_songs=6, max_anon_bytes=64)
            self.assertFalse(lru_b.can_keep_anon_bytes(0))
            self.assertTrue(lru_b.can_keep_anon_bytes(32))
            lru_b.get_or_load(
                "mm_keep", lambda: np.load(mm_path, mmap_mode="r", allow_pickle=False)
            )
            lru_b.get_or_load("b1", lambda: np.zeros((2, 4), dtype=np.float32))  # 32B
            self.assertEqual(lru_b.anon_bytes, 32)
            self.assertTrue(lru_b.can_keep_anon_bytes(32))
            self.assertFalse(lru_b.can_keep_anon_bytes(40))
            lru_b.get_or_load("b2", lambda: np.zeros((2, 4), dtype=np.float32))  # 32B
            self.assertEqual(lru_b.anon_bytes, 64)
            # Single entry larger than max_anon_bytes must NOT evict pinned entries.
            huge = lru_b.get_or_load(
                "huge", lambda: np.zeros((4, 8), dtype=np.float32)
            )  # 128B
            self.assertEqual(huge.shape, (4, 8))
            self.assertFalse(lru_b.contains("huge"))
            self.assertTrue(lru_b.contains("b1"))
            self.assertTrue(lru_b.contains("b2"))
            lru_b.get_or_load("b3", lambda: np.zeros((2, 4), dtype=np.float32))  # 32B
            self.assertTrue(lru_b.contains("mm_keep"))
            self.assertFalse(lru_b.contains("b1"))
            self.assertTrue(lru_b.contains("b2"))
            self.assertTrue(lru_b.contains("b3"))
            self.assertEqual(lru_b.anon_bytes, 64)
            # max_anon_bytes=0 disables anonymous retention completely (even 0-byte arrays).
            lru_zero = dataset_cache.LazyMertBeatCache(max_songs=2, max_anon_bytes=0)
            self.assertFalse(lru_zero.can_keep_anon_bytes(0))
            self.assertFalse(lru_zero.can_keep_anon_bytes(8))
            with lru_zero.reserve_anon_bytes(0) as got_z:
                self.assertFalse(got_z)
            lru_zero.get_or_load("z0", lambda: np.zeros((0,), dtype=np.float32))
            lru_zero.get_or_load("z1", lambda: np.zeros((2, 4), dtype=np.float32))
            self.assertFalse(lru_zero.contains("z0"))
            self.assertFalse(lru_zero.contains("z1"))
            # Unbounded cache always grants reserve_anon_bytes.
            lru_unb = dataset_cache.LazyMertBeatCache(max_songs=2)
            self.assertTrue(lru_unb.can_keep_anon_bytes(10**9))
            with lru_unb.reserve_anon_bytes(10**9) as got_u:
                self.assertTrue(got_u)
            # Single-SSL val on <40 GiB hosts also delegates to val_lazy_cache_cap.
            for low_gib, expected_val in ((16.0, 2), (24.0, 8)):
                with mock.patch.object(
                    datasets, "read_system_ram_gib", return_value=low_gib, autospec=True
                ):
                    self.assertEqual(
                        dataset_cache.effective_lazy_cache_size(
                            1024, has_ssd_cache=True, n_ssl_streams=1, split="val"
                        ),
                        expected_val,
                    )
                    self.assertEqual(
                        dataset_cache.effective_lazy_cache_size(
                            1024, has_ssd_cache=False, n_ssl_streams=1, split="val"
                        ),
                        expected_val,
                    )
            # Concurrent make_lazy_song_loader calls through get_or_load hold reservation
            # across insertion so pinned songs are never evicted by racing threads.
            # Use arrays larger than the 128B .npy header (2 beats * 4 frames * 64 = 2048B,
            # ssd_size = 2176B) with budget 4400B so 2*ssd_size (4352) <= budget < 2*arr + ssd_size (6272),
            # guaranteeing exactly 2 RAM pins + 2 memmaps under every thread interleaving.
            race_dir = pathlib.Path(tmpdir) / "race_ssd"
            race_dir.mkdir()
            race_bt = np.linspace(0.0, 2.0, 3, dtype=np.float64)
            race_songs = []
            for idx_r in range(4):
                s_path = pathlib.Path(tmpdir) / f"race_{idx_r}.ogg"
                s_path.write_bytes(b"")
                np.save(
                    s_path.with_suffix(".mert.npy"),
                    np.full((20, 64), float(idx_r + 1), dtype=np.float32),
                )
                race_songs.append((f"race_{idx_r}", s_path))
            # Pre-populate SSD cache files via warm loader (each .npy is 2176B on disk, 2048B array).
            seed_cache = dataset_cache.LazyMertBeatCache(max_songs=8)
            with mock.patch("shutil.disk_usage", return_value=high_disk, autospec=True):
                for sk_r, sp_r in race_songs:
                    dataset_cache.make_lazy_song_loader(
                        cache=seed_cache,
                        song_key=sk_r,
                        audio_key=str(sp_r),
                        beat_times=race_bt,
                        n_frames=4,
                        mert_cache_suffix=".mert.npy",
                        mert_cache_dtype="float32",
                        beat_cache_dir=race_dir,
                        keep_in_ram=False,
                        max_cache_bytes=1024**3,
                    )(2)
            # Budget fits 2 SSD files (4352B) but never a 3rd (2*2048 + 2176 = 6272B) ->
            # 2 stay pinned in RAM, 2 cleanly fall back to memmap, 0 evictions under any schedule.
            conc_cache = dataset_cache.LazyMertBeatCache(
                max_songs=8, max_anon_bytes=4400
            )
            race_loaders = [
                dataset_cache.make_lazy_song_loader(
                    cache=conc_cache,
                    song_key=sk_r,
                    audio_key=str(sp_r),
                    beat_times=race_bt,
                    n_frames=4,
                    mert_cache_suffix=".mert.npy",
                    mert_cache_dtype="float32",
                    beat_cache_dir=race_dir,
                    keep_in_ram=True,
                    max_cache_bytes=1024**3,
                )
                for sk_r, sp_r in race_songs
            ]
            conc_barrier = threading.Barrier(4)
            race_out: list[np.ndarray] = []
            race_lock = threading.Lock()

            def _race_worker(fn) -> None:
                conc_barrier.wait()
                arr = fn(2)
                with race_lock:
                    race_out.append(arr)

            threads = [
                threading.Thread(target=_race_worker, args=(fn,)) for fn in race_loaders
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
            self.assertEqual(len(race_out), 4)
            n_memmap = sum(1 for a in race_out if isinstance(a, np.memmap))
            self.assertEqual(n_memmap, 2)
            self.assertEqual(conc_cache.cached_song_count, 4)
            self.assertLessEqual(conc_cache.anon_bytes, 4400)

            # Combined train + val RAM headroom holds across 48 / 53 / 83.5 GiB hosts.
            for host_gib in (48.0, 53.0, 83.5):
                with (
                    mock.patch.dict(
                        os.environ, {"STEPCOVNET_LAZY_MERT_MAX_SONGS": ""}, clear=False
                    ),
                    mock.patch.object(
                        datasets,
                        "read_system_ram_gib",
                        return_value=host_gib,
                        autospec=True,
                    ),
                ):
                    val_b = dataset_cache.resolve_val_anon_cache_bytes("val")
                    assert val_b is not None
                    val_gib = val_b / float(1024**3)
                    for streams, n_f in ((1, 24), (2, 48), (3, 24), (3, 48)):
                        cap = dataset_cache.effective_lazy_cache_size(
                            1024,
                            has_ssd_cache=True,
                            n_ssl_streams=streams,
                            split="train",
                            n_frames_per_beat=n_f,
                        )
                        per_song = (
                            0.10 * (float(streams) / 3.0) * (2.0 if n_f >= 48 else 1.0)
                        )
                        train_gib = cap * per_song
                        headroom = host_gib - (train_gib + val_gib)
                        self.assertGreaterEqual(
                            headroom,
                            22.5,
                            msg=f"host={host_gib} s={streams} f={n_f} train={train_gib:.2f} val={val_gib:.2f}",
                        )

            # safe_file_size returning None must NOT bypass max_anon_bytes.
            from stepcovnet.core import disk_cache as core_disk_cache

            song_a = pathlib.Path(tmpdir) / "ov_a.ogg"
            song_b = pathlib.Path(tmpdir) / "ov_b.ogg"
            song_a.write_bytes(b"")
            song_b.write_bytes(b"")
            np.save(song_a.with_suffix(".mert.npy"), np.ones((20, 4), dtype=np.float32))
            np.save(song_b.with_suffix(".mert.npy"), np.ones((20, 4), dtype=np.float32))
            ov_dir = pathlib.Path(tmpdir) / "ov_ssd"
            bt = np.linspace(0.0, 2.0, 3, dtype=np.float64)
            ov_cache = dataset_cache.LazyMertBeatCache(max_songs=4, max_anon_bytes=512)
            la = dataset_cache.make_lazy_song_loader(
                cache=ov_cache,
                song_key="ov_a",
                audio_key=str(song_a),
                beat_times=bt,
                n_frames=4,
                mert_cache_suffix=".mert.npy",
                mert_cache_dtype="float32",
                beat_cache_dir=ov_dir,
                keep_in_ram=True,
                max_cache_bytes=1024**3,
            )
            lb = dataset_cache.make_lazy_song_loader(
                cache=ov_cache,
                song_key="ov_b",
                audio_key=str(song_b),
                beat_times=bt,
                n_frames=4,
                mert_cache_suffix=".mert.npy",
                mert_cache_dtype="float32",
                beat_cache_dir=ov_dir,
                keep_in_ram=True,
                max_cache_bytes=1024**3,
            )
            with mock.patch("shutil.disk_usage", return_value=high_disk, autospec=True):
                arr_a = la(2)
                arr_b = lb(2)
                self.assertFalse(isinstance(arr_a, np.memmap))
                self.assertFalse(isinstance(arr_b, np.memmap))
                # Reloading from SSD with safe_file_size -> None falls back to mmap conservatively.
                stat_none_cache = dataset_cache.LazyMertBeatCache(
                    max_songs=4, max_anon_bytes=1024
                )
                la_none = dataset_cache.make_lazy_song_loader(
                    cache=stat_none_cache,
                    song_key="ov_a",
                    audio_key=str(song_a),
                    beat_times=bt,
                    n_frames=4,
                    mert_cache_suffix=".mert.npy",
                    mert_cache_dtype="float32",
                    beat_cache_dir=ov_dir,
                    keep_in_ram=True,
                    max_cache_bytes=1024**3,
                )
                with mock.patch.object(
                    core_disk_cache, "safe_file_size", return_value=None, autospec=True
                ):
                    self.assertIsInstance(la_none(2), np.memmap)
                # Reloading from SSD on a tight cache falls back to mmap without evicting pinned RAM.
                tight_cache = dataset_cache.LazyMertBeatCache(
                    max_songs=4, max_anon_bytes=16
                )
                la_ssd = dataset_cache.make_lazy_song_loader(
                    cache=tight_cache,
                    song_key="ov_a",
                    audio_key=str(song_a),
                    beat_times=bt,
                    n_frames=4,
                    mert_cache_suffix=".mert.npy",
                    mert_cache_dtype="float32",
                    beat_cache_dir=ov_dir,
                    keep_in_ram=True,
                    max_cache_bytes=1024**3,
                )
                arr_mm = la_ssd(2)
                self.assertIsInstance(arr_mm, np.memmap)
                # Fresh SSD write when keep_in_ram=True but over budget returns memmap.
                song_c = pathlib.Path(tmpdir) / "ov_c.ogg"
                song_c.write_bytes(b"")
                np.save(
                    song_c.with_suffix(".mert.npy"), np.ones((20, 4), dtype=np.float32)
                )
                lc = dataset_cache.make_lazy_song_loader(
                    cache=tight_cache,
                    song_key="ov_c",
                    audio_key=str(song_c),
                    beat_times=bt,
                    n_frames=4,
                    mert_cache_suffix=".mert.npy",
                    mert_cache_dtype="float32",
                    beat_cache_dir=ov_dir,
                    keep_in_ram=True,
                    max_cache_bytes=1024**3,
                )
                arr_c = lc(2)
                self.assertIsInstance(arr_c, np.memmap)
                # Shape-mismatched and corrupt SSD cache hits under keep_in_ram=True
                # must roll back the pre-reserved anonymous-RAM bytes cleanly.
                ssd_a = dataset_cache.beat_mert_cache_path(
                    ov_dir,
                    song_key="ov_a",
                    mert_path=song_a.with_suffix(".mert.npy"),
                    n_frames=4,
                    mert_cache_dtype="float32",
                    beat_times=bt,
                )
                assert ssd_a is not None
                np.save(ssd_a, np.ones((2, 2, 4), dtype=np.float32))
                rb_cache = dataset_cache.LazyMertBeatCache(
                    max_songs=4, max_anon_bytes=4096
                )
                la_bad_shape = dataset_cache.make_lazy_song_loader(
                    cache=rb_cache,
                    song_key="ov_a",
                    audio_key=str(song_a),
                    beat_times=bt,
                    n_frames=4,
                    mert_cache_suffix=".mert.npy",
                    mert_cache_dtype="float32",
                    beat_cache_dir=ov_dir,
                    keep_in_ram=True,
                    max_cache_bytes=1024**3,
                )
                self.assertEqual(la_bad_shape(2).shape, (2, 4, 4))
                ssd_a.write_bytes(b"corrupt_npy_bytes")
                rb_cache2 = dataset_cache.LazyMertBeatCache(
                    max_songs=4, max_anon_bytes=4096
                )
                la_corrupt = dataset_cache.make_lazy_song_loader(
                    cache=rb_cache2,
                    song_key="ov_a",
                    audio_key=str(song_a),
                    beat_times=bt,
                    n_frames=4,
                    mert_cache_suffix=".mert.npy",
                    mert_cache_dtype="float32",
                    beat_cache_dir=ov_dir,
                    keep_in_ram=True,
                    max_cache_bytes=1024**3,
                )
                self.assertEqual(la_corrupt(2).shape, (2, 4, 4))

    def test_min_avail_ram_bytes_headroom_guard_and_meminfo_helpers(self) -> None:
        """Live MemAvailable headroom floor denies anon pins before OOM and falls back to mmap."""
        # read_available_ram_gib handles real/missing/malformed /proc/meminfo cleanly.
        real_avail = dataset_cache.read_available_ram_gib()
        if pathlib.Path("/proc/meminfo").is_file():
            assert real_avail is not None and real_avail > 0.0
        with mock.patch.object(
            pathlib.Path, "read_text", side_effect=OSError("no proc"), autospec=True
        ):
            self.assertIsNone(dataset_cache.read_available_ram_gib())
        with mock.patch.object(
            pathlib.Path,
            "read_text",
            return_value="MemTotal: 1048576 kB\n",
            autospec=True,
        ):
            self.assertIsNone(dataset_cache.read_available_ram_gib())
        with mock.patch.object(
            pathlib.Path,
            "read_text",
            return_value="MemAvailable: not_an_int kB\n",
            autospec=True,
        ):
            self.assertIsNone(dataset_cache.read_available_ram_gib())

        # resolve_val_anon_min_avail_bytes only active for val on >= 48 GiB hosts.
        with mock.patch.object(
            datasets, "read_system_ram_gib", return_value=53.0, autospec=True
        ):
            self.assertEqual(
                dataset_cache.resolve_val_anon_min_avail_bytes("val"),
                int(dataset_cache.MIN_ANON_RAM_HEADROOM_GIB * float(1024**3)),
            )
            self.assertIsNone(dataset_cache.resolve_val_anon_min_avail_bytes("train"))
        with mock.patch.object(
            datasets, "read_system_ram_gib", return_value=40.0, autospec=True
        ):
            self.assertIsNone(dataset_cache.resolve_val_anon_min_avail_bytes("val"))

        # min_avail_ram_bytes <= 0 normalizes to disabled (None).
        disabled_floor = dataset_cache.LazyMertBeatCache(
            max_songs=4, min_avail_ram_bytes=0
        )
        self.assertTrue(disabled_floor.can_keep_anon_bytes(1024))
        self.assertTrue(disabled_floor.try_reserve_anon_bytes(1024))

        # LazyMertBeatCache enforces min_avail_ram_bytes on both can_keep and try_reserve,
        # supports already_allocated=True (post-write pinning), and handles NaN safely.
        floor_bytes = 6 * (1024**3)
        cache = dataset_cache.LazyMertBeatCache(
            max_songs=8,
            max_anon_bytes=20 * (1024**3),
            min_avail_ram_bytes=floor_bytes,
        )
        chunk = 1 * (1024**3)
        with mock.patch.object(
            datasets, "read_available_ram_gib", return_value=10.0, autospec=True
        ):
            self.assertTrue(cache.can_keep_anon_bytes(chunk))
            self.assertTrue(cache.try_reserve_anon_bytes(chunk))
            self.assertFalse(cache.can_keep_anon_bytes(0))
            self.assertFalse(cache.try_reserve_anon_bytes(0))
            # Nested reservation preserves outer reservation on inner release.
            with cache.reserve_anon_bytes(chunk) as nested_ok:
                self.assertTrue(nested_ok)
                self.assertEqual(cache._reserved_anon_bytes, 2 * chunk)
            self.assertEqual(cache._reserved_anon_bytes, chunk)
        cache.release_thread_anon_reservation()
        self.assertEqual(cache._reserved_anon_bytes, 0)
        # Below floor for new alloc (6.5 GiB - 1 GiB < 6 GiB), allowed if already_allocated.
        with mock.patch.object(
            datasets, "read_available_ram_gib", return_value=6.5, autospec=True
        ):
            self.assertFalse(cache.can_keep_anon_bytes(chunk))
            self.assertFalse(cache.try_reserve_anon_bytes(chunk))
            self.assertTrue(cache.can_keep_anon_bytes(chunk, already_allocated=True))
            self.assertTrue(cache.try_reserve_anon_bytes(chunk, already_allocated=True))
        cache.release_thread_anon_reservation()
        # Unknown / non-finite MemAvailable does not block pinning.
        for bad_avail in (None, float("nan"), -1.0):
            with mock.patch.object(
                datasets,
                "read_available_ram_gib",
                return_value=bad_avail,
                autospec=True,
            ):
                self.assertTrue(cache.can_keep_anon_bytes(chunk))
                self.assertTrue(cache.try_reserve_anon_bytes(chunk))
            cache.release_thread_anon_reservation()
        # End-to-end make_lazy_song_loader without SSD cache respects min_avail_ram_bytes
        # and max_anon_bytes in get_or_load without caching or evicting pinned entries.
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            a1 = root / "s1.ogg"
            a2 = root / "s2.ogg"
            a1.write_bytes(b"")
            a2.write_bytes(b"")
            np.save(a1.with_suffix(".mert.npy"), np.ones((40, 4), dtype=np.float32))
            np.save(a2.with_suffix(".mert.npy"), np.ones((40, 4), dtype=np.float32))
            bt1 = np.linspace(0.0, 1.0, 2, dtype=np.float64)
            bt2 = np.linspace(0.0, 2.0, 3, dtype=np.float64)
            # s1: 1 beat * 4 * 4 * 4B = 64B; s2: 2 beats * 4 * 4 * 4B = 128B.
            no_ssd_cache = dataset_cache.LazyMertBeatCache(
                max_songs=4, max_anon_bytes=160, min_avail_ram_bytes=floor_bytes
            )
            with mock.patch.object(
                dataset_cache,
                "resolve_beat_mert_cache_dir",
                return_value=None,
                autospec=True,
            ):
                l1 = dataset_cache.make_lazy_song_loader(
                    cache=no_ssd_cache,
                    song_key="s1",
                    audio_key=str(a1),
                    beat_times=bt1,
                    n_frames=4,
                    mert_cache_suffix=".mert.npy",
                    mert_cache_dtype="float32",
                    beat_cache_dir=None,
                    keep_in_ram=True,
                )
                l2 = dataset_cache.make_lazy_song_loader(
                    cache=no_ssd_cache,
                    song_key="s2",
                    audio_key=str(a2),
                    beat_times=bt2,
                    n_frames=4,
                    mert_cache_suffix=".mert.npy",
                    mert_cache_dtype="float32",
                    beat_cache_dir=None,
                    keep_in_ram=True,
                )
            with mock.patch.object(
                datasets, "read_available_ram_gib", return_value=10.0, autospec=True
            ):
                self.assertEqual(l1(1).shape, (1, 4, 4))
                self.assertTrue(no_ssd_cache.contains("s1"))
                # Active 40B reservation leaves 160-40=120B < 128B (s2), so unreserved
                # s2 returns uncached without stealing reserved budget or evicting s1.
                with no_ssd_cache.reserve_anon_bytes(40) as got_res:
                    self.assertTrue(got_res)
                    self.assertEqual(l2(2).shape, (2, 4, 4))
                    self.assertTrue(no_ssd_cache.contains("s1"))
                    self.assertFalse(no_ssd_cache.contains("s2"))
                # Without active reservation, LRU eviction keeps anon_bytes <= 160.
                self.assertEqual(l2(2).shape, (2, 4, 4))
                self.assertLessEqual(no_ssd_cache.anon_bytes, 160)
            # Low MemAvailable prevents unreserved cold load from caching at all.
            floor_only = dataset_cache.LazyMertBeatCache(
                max_songs=4, min_avail_ram_bytes=floor_bytes
            )
            with mock.patch.object(
                dataset_cache,
                "resolve_beat_mert_cache_dir",
                return_value=None,
                autospec=True,
            ):
                lf = dataset_cache.make_lazy_song_loader(
                    cache=floor_only,
                    song_key="sf",
                    audio_key=str(a1),
                    beat_times=bt2,
                    n_frames=4,
                    mert_cache_suffix=".mert.npy",
                    mert_cache_dtype="float32",
                    beat_cache_dir=None,
                    keep_in_ram=True,
                )
            with mock.patch.object(
                datasets, "read_available_ram_gib", return_value=5.0, autospec=True
            ):
                self.assertFalse(floor_only.can_keep_anon_bytes(chunk))
                self.assertFalse(floor_only.try_reserve_anon_bytes(chunk))
                self.assertEqual(lf(2).shape, (2, 4, 4))
                self.assertFalse(floor_only.contains("sf"))
            # Nested reservation unwind leaves outer thread stack non-empty.
            nested_cache = dataset_cache.LazyMertBeatCache(
                max_songs=4, max_anon_bytes=512
            )
            with nested_cache.reserve_anon_bytes(64) as outer_ok:
                self.assertTrue(outer_ok)

                def _nested_load() -> np.ndarray:
                    self.assertTrue(nested_cache.try_reserve_anon_bytes(32))
                    return np.ones((2, 4, 4), dtype=np.float32)

                self.assertEqual(
                    nested_cache.get_or_load("nest", _nested_load).shape, (2, 4, 4)
                )
            # Mid-RAM (44 GiB, 32 GiB) host tiers in effective_lazy_cache_size.
            for mid_gib in (44.0, 32.0):
                with mock.patch.object(
                    datasets, "read_system_ram_gib", return_value=mid_gib, autospec=True
                ):
                    cap_mid = dataset_cache.effective_lazy_cache_size(
                        512, has_ssd_cache=True, n_ssl_streams=2, split="train"
                    )
                    self.assertGreaterEqual(cap_mid, 64)
            # Corrupt SSD cache under keep_in_ram=False falls back cleanly to source.
            ssd_dir = root / "ssd_corrupt_mmap"
            ssd_dir.mkdir()
            mm_cache = dataset_cache.LazyMertBeatCache(max_songs=4)
            l_mm = dataset_cache.make_lazy_song_loader(
                cache=mm_cache,
                song_key="corrupt_mm",
                audio_key=str(a1),
                beat_times=bt1,
                n_frames=4,
                mert_cache_suffix=".mert.npy",
                mert_cache_dtype="float32",
                beat_cache_dir=ssd_dir,
                keep_in_ram=False,
            )
            self.assertEqual(l_mm(1).shape, (1, 4, 4))
            mm_files = list(ssd_dir.glob("*.npy"))
            self.assertEqual(len(mm_files), 1)
            np.save(mm_files[0], np.ones((1, 2, 4), dtype=np.float32))
            mm_cache.clear()
            self.assertEqual(l_mm(1).shape, (1, 4, 4))
            mm_files[0].write_bytes(b"corrupt_npy_bytes")
            mm_cache.clear()
            self.assertEqual(l_mm(1).shape, (1, 4, 4))
