from __future__ import annotations

import os
import pathlib
import shutil
import tempfile
import time
import unittest
from unittest import mock

from stepcovnet.core import disk_cache


class DiskCacheTest(unittest.TestCase):
    def setUp(self) -> None:
        disk_cache.reset_dir_size_tracker()

    def tearDown(self) -> None:
        disk_cache.reset_dir_size_tracker()

    def test_resolve_xdg_cache_dir_honors_env_and_fallback(self) -> None:
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": "/tmp/custom_xdg"}):
            self.assertEqual(
                disk_cache.resolve_xdg_cache_dir("stepcovnet", "sub"),
                pathlib.Path("/tmp/custom_xdg/stepcovnet/sub"),
            )
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": ""}):
            self.assertEqual(
                disk_cache.resolve_xdg_cache_dir("stepcovnet"),
                pathlib.Path.home() / ".cache" / "stepcovnet",
            )

    def test_resolve_cache_max_bytes_valid_and_invalid_overrides(self) -> None:
        self.assertEqual(disk_cache.DEFAULT_AUX_CACHE_MAX_GIB, 48.0)
        env_var = "STEPCOVNET_TEST_CACHE_MAX_GIB"
        with mock.patch.dict(os.environ, {env_var: ""}):
            self.assertEqual(
                disk_cache.resolve_cache_max_bytes(env_var, 2.0),
                2 * 1024**3,
            )
        with mock.patch.dict(os.environ, {env_var: "0.5"}):
            self.assertEqual(
                disk_cache.resolve_cache_max_bytes(env_var, 2.0),
                512 * 1024**2,
            )
        for bad in ("not-a-number", "-1", "0", "nan", "inf"):
            with (
                mock.patch.dict(os.environ, {env_var: bad}),
                self.assertWarns(UserWarning),
            ):
                self.assertEqual(
                    disk_cache.resolve_cache_max_bytes(env_var, 4.0),
                    4 * 1024**3,
                )

    def test_touch_cache_hit_throttles_and_handles_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            missing = root / "missing.npy"
            self.assertFalse(disk_cache.touch_cache_hit(missing))

            target = root / "item.npy"
            target.write_bytes(b"abc")
            now = time.time()
            os.utime(target, (now - 10, now - 10))
            self.assertFalse(
                disk_cache.touch_cache_hit(target, min_interval_seconds=60.0)
            )

            os.utime(target, (now - 7200, now - 7200))
            self.assertTrue(
                disk_cache.touch_cache_hit(target, min_interval_seconds=60.0)
            )
            self.assertGreater(target.stat().st_mtime, now - 5)

            os.utime(target, (now - 7200, now - 7200))
            with mock.patch.object(
                disk_cache.os, "utime", side_effect=OSError("ro"), autospec=True
            ):
                self.assertFalse(
                    disk_cache.touch_cache_hit(target, min_interval_seconds=60.0)
                )

    def test_enforce_disk_cache_budget_prunes_oldest_stale_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            missing_dir = root / "does_not_exist"
            self.assertEqual(
                disk_cache.enforce_disk_cache_budget(missing_dir, max_bytes=100),
                (0, 0),
            )

            old_a = root / "old_a.npy"
            old_b = root / "old_b.npy"
            protected = root / "protected.npy"
            fresh = root / "fresh.npy"
            hidden = root / ".tmp.npy"
            ignored = root / "notes.txt"
            subdir = root / "nested.npy"
            subdir.mkdir()
            for p in (old_a, old_b, protected, fresh, hidden, ignored):
                p.write_bytes(b"x" * 1000)

            now = time.time()
            os.utime(old_a, (now - 900, now - 900))
            os.utime(protected, (now - 800, now - 800))
            os.utime(old_b, (now - 700, now - 700))
            os.utime(fresh, (now - 5, now - 5))

            # Already within budget -> no eviction.
            self.assertEqual(
                disk_cache.enforce_disk_cache_budget(
                    root, max_bytes=10_000, suffixes=(".npy",), min_age_seconds=300.0
                ),
                (0, 0),
            )

            # Budget of 3500 bytes across 4000 bytes -> evicts only oldest (old_a),
            # then breaks early before touching old_b.
            evicted_one, freed_one = disk_cache.enforce_disk_cache_budget(
                root,
                max_bytes=3500,
                suffixes=(".npy",),
                min_age_seconds=300.0,
                protected_filenames=(protected,),
            )
            self.assertEqual((evicted_one, freed_one), (1, 1000))
            self.assertFalse(old_a.exists())
            self.assertTrue(old_b.exists())

            # Budget of 2500 bytes across remaining 3000 bytes -> evicts old_b,
            # preserving protected, fresh, hidden, ignored, and subdir.
            evicted, freed = disk_cache.enforce_disk_cache_budget(
                root,
                max_bytes=2500,
                suffixes=(".npy",),
                min_age_seconds=300.0,
                protected_filenames=(protected,),
            )
            self.assertEqual((evicted, freed), (1, 1000))
            self.assertFalse(old_b.exists())
            self.assertTrue(protected.exists())
            self.assertTrue(fresh.exists())
            self.assertTrue(hidden.exists())
            self.assertTrue(ignored.exists())
            self.assertTrue(subdir.is_dir())

    def test_enforce_disk_cache_budget_handles_max_evict_and_unlink_errors(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            f1 = root / "a.npy"
            f2 = root / "b.npy"
            f3 = root / "c.npy"
            now = time.time()
            for idx, p in enumerate((f1, f2, f3)):
                p.write_bytes(b"x" * 1000)
                os.utime(p, (now - 1000 + idx * 10, now - 1000 + idx * 10))

            evicted, freed = disk_cache.enforce_disk_cache_budget(
                root,
                max_bytes=500,
                suffixes=(".npy",),
                min_age_seconds=300.0,
                max_evict=1,
            )
            self.assertEqual((evicted, freed), (1, 1000))
            self.assertFalse(f1.exists())
            self.assertTrue(f2.exists())

            # Simulate FileNotFoundError and OSError during unlink.
            real_unlink = pathlib.Path.unlink

            def _flaky_unlink(
                self_path: pathlib.Path, missing_ok: bool = False
            ) -> None:
                if self_path.name == "b.npy":
                    raise FileNotFoundError(self_path)
                if self_path.name == "c.npy":
                    raise PermissionError(self_path)
                real_unlink(self_path, missing_ok=missing_ok)

            with mock.patch.object(pathlib.Path, "unlink", _flaky_unlink):
                evicted2, freed2 = disk_cache.enforce_disk_cache_budget(
                    root, max_bytes=0, suffixes=(".npy",), min_age_seconds=300.0
                )
            self.assertEqual((evicted2, freed2), (0, 0))

    def test_can_write_to_cache_and_record_write_enforce_size_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            (root / "existing.npy").write_bytes(b"x" * 600)
            plenty_free = shutil._ntuple_diskusage(10_000, 1_000, 9_000)

            # Recording a write on an untracked directory is a safe no-op.
            disk_cache.record_cache_write(root, 100, suffixes=(".npy",))

            with mock.patch.object(
                disk_cache.shutil, "disk_usage", return_value=plenty_free, autospec=True
            ):
                # Without max_bytes, only free-space floor applies.
                self.assertTrue(
                    disk_cache.can_write_to_cache(
                        root, 500, min_free_bytes=1000, max_bytes=None
                    )
                )
                # Incoming alone exceeds max_bytes -> rejected without scanning.
                self.assertFalse(
                    disk_cache.can_write_to_cache(
                        root, 1200, min_free_bytes=1000, max_bytes=1000
                    )
                )
                # 600 + 300 <= 1000 -> allowed.
                self.assertTrue(
                    disk_cache.can_write_to_cache(
                        root,
                        300,
                        min_free_bytes=1000,
                        max_bytes=1000,
                        suffixes=(".npy",),
                    )
                )
                # Record write -> tracked becomes 900; next 200 rejected in O(1).
                disk_cache.record_cache_write(root, 300, suffixes=(".npy",))
                disk_cache.record_cache_write(root, 0, suffixes=(".npy",))
                self.assertFalse(
                    disk_cache.can_write_to_cache(
                        root,
                        200,
                        min_free_bytes=1000,
                        max_bytes=1000,
                        suffixes=(".npy",),
                    )
                )
                # record_cache_write must NOT extend tracker TTL: when refresh_seconds
                # elapses, external writes on disk are rescanned and detected.
                (root / "external.npy").write_bytes(b"y" * 500)
                self.assertFalse(
                    disk_cache.can_write_to_cache(
                        root,
                        50,
                        min_free_bytes=1000,
                        max_bytes=1000,
                        suffixes=(".npy",),
                        refresh_seconds=0.0,
                    )
                )
                (root / "external.npy").unlink()
                disk_cache.measure_dir_bytes(root, suffixes=(".npy",))
                disk_cache.record_cache_write(root, 300, suffixes=(".npy",))
                # Free-space floor failure -> rejected.
                self.assertFalse(
                    disk_cache.can_write_to_cache(
                        root,
                        100,
                        min_free_bytes=9500,
                        max_bytes=10_000,
                        suffixes=(".npy",),
                    )
                )

            # Pre-queried free_bytes avoids shutil.disk_usage call.
            with mock.patch.object(
                disk_cache.shutil,
                "disk_usage",
                side_effect=AssertionError("should not query disk_usage"),
                autospec=True,
            ):
                self.assertTrue(
                    disk_cache.can_write_to_cache(
                        root,
                        100,
                        min_free_bytes=1000,
                        max_bytes=1000,
                        suffixes=(".npy",),
                        free_bytes=5000,
                    )
                )

            # OSError from disk_usage fails closed.
            with mock.patch.object(
                disk_cache.shutil,
                "disk_usage",
                side_effect=OSError("statvfs failed"),
                autospec=True,
            ):
                self.assertFalse(
                    disk_cache.can_write_to_cache(root, 100, min_free_bytes=100)
                )

    def test_measure_dir_bytes_and_safe_file_size_handle_missing_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            missing = root / "missing"
            self.assertEqual(disk_cache.measure_dir_bytes(missing), 0)
            self.assertEqual(disk_cache.safe_file_size(missing), 0)
            sample = root / "a.npy"
            sample.write_bytes(b"12345")
            self.assertEqual(disk_cache.safe_file_size(sample), 5)
            self.assertEqual(disk_cache.measure_dir_bytes(root, suffixes=(".npy",)), 5)

            # Vanished file raising OSError on entry.stat() is skipped cleanly.
            class _VanishedEntry:
                name = "gone.npy"
                path = str(root / "gone.npy")

                def stat(self, *, follow_symlinks: bool = True) -> os.stat_result:
                    raise FileNotFoundError(self.path)

            class _FakeScanDir:
                def __enter__(self) -> list[_VanishedEntry]:
                    return [_VanishedEntry()]

                def __exit__(self, *args: object) -> None:
                    return None

            with mock.patch.object(
                disk_cache.os, "scandir", return_value=_FakeScanDir(), autospec=True
            ):
                self.assertEqual(
                    disk_cache.measure_dir_bytes(root, suffixes=(".npy",)), 0
                )

    def test_enforce_budget_and_tracker_handle_enametoolong_and_symlink_loops(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            too_long = root / ("x" * 300)
            self.assertEqual(
                disk_cache.enforce_disk_cache_budget(too_long, max_bytes=100),
                (0, 0),
            )
            # Explicit OSError on is_dir() covers Python 3.13/3.14 where long paths return False.
            with mock.patch.object(
                pathlib.Path,
                "is_dir",
                side_effect=OSError("permission denied"),
                autospec=True,
            ):
                self.assertEqual(
                    disk_cache.enforce_disk_cache_budget(root, max_bytes=100),
                    (0, 0),
                )

            loop_a = root / "loop_a"
            loop_b = root / "loop_b"
            loop_a.symlink_to(loop_b)
            loop_b.symlink_to(loop_a)
            self.assertEqual(disk_cache.measure_dir_bytes(loop_a), 0)

            keep_abs = root / "keep_abs.npy"
            keep_rel = root / "keep_rel.npy"
            evict_file = root / "evict.npy"
            keep_abs.write_bytes(b"a" * 1000)
            keep_rel.write_bytes(b"r" * 1000)
            evict_file.write_bytes(b"e" * 1000)
            old_ts = time.time() - 900
            os.utime(keep_abs, (old_ts - 120, old_ts - 120))
            os.utime(keep_rel, (old_ts - 60, old_ts - 60))
            os.utime(evict_file, (old_ts, old_ts))

            # Even when Path.resolve raises RuntimeError (symlink loop / Py3.14 coverage),
            # lexical fallback normalizes both absolute `..` paths AND relative paths.
            unnormalized_abs = root / "sub" / ".." / "keep_abs.npy"
            rel_keep = pathlib.Path(os.path.relpath(keep_rel, pathlib.Path.cwd()))
            self.assertIn("..", str(unnormalized_abs))
            self.assertFalse(rel_keep.is_absolute())
            with mock.patch.object(
                pathlib.Path,
                "resolve",
                side_effect=RuntimeError("Symlink loop"),
                autospec=True,
            ):
                evicted, freed = disk_cache.enforce_disk_cache_budget(
                    root,
                    max_bytes=2000,
                    suffixes=(".npy",),
                    min_age_seconds=300.0,
                    protected_filenames=(unnormalized_abs, rel_keep),
                )
            self.assertEqual((evicted, freed), (1, 1000))
            self.assertTrue(keep_abs.exists())
            self.assertTrue(keep_rel.exists())
            self.assertFalse(evict_file.exists())
