import os
import pathlib
import tempfile
import unittest
from unittest import mock

from stepcovnet.core import wsl_gpu, wsl_gpu_lock


class WslGpuLockTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._lock_path = pathlib.Path(self._tmpdir.name) / "gpu_wsl.lock"
        self._lock_patcher = mock.patch.object(
            wsl_gpu_lock,
            "lock_path",
            autospec=True,
            return_value=self._lock_path,
        )
        self._lock_patcher.start()

    def tearDown(self) -> None:
        self._lock_patcher.stop()
        self._tmpdir.cleanup()

    def test_acquire_and_release(self) -> None:
        wsl_gpu_lock.acquire_gpu_lock("job_a")
        payload = wsl_gpu_lock.read_lock()
        assert payload is not None
        self.assertEqual(payload["job"], "job_a")
        self.assertEqual(int(payload["pid"]), os.getpid())
        wsl_gpu_lock.release_gpu_lock("job_a")
        self.assertIsNone(wsl_gpu_lock.read_lock())

    def test_second_acquire_raises(self) -> None:
        wsl_gpu_lock.acquire_gpu_lock("job_a")
        try:
            with self.assertRaises(RuntimeError):
                wsl_gpu_lock.acquire_gpu_lock("job_b")
        finally:
            wsl_gpu_lock.release_gpu_lock("job_a")

    def test_clear_stale_lock_when_pid_dead(self) -> None:
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path.write_text(
            '{"job":"old","pid":999999,"platform":"linux","started_at":"2026-01-01"}\n',
            encoding="utf-8",
        )
        with (
            mock.patch.object(wsl_gpu, "is_windows", return_value=False, autospec=True),
            mock.patch.object(
                os, "kill", side_effect=ProcessLookupError, autospec=True
            ) as mock_kill,
        ):
            self.assertTrue(wsl_gpu_lock.clear_stale_lock())
        mock_kill.assert_called_once_with(999999, 0)
        self.assertFalse(self._lock_path.is_file())

    def test_gpu_job_lock_skips_when_parent_holds(self) -> None:
        with (
            mock.patch.dict(os.environ, {"STEPCOVNET_GPU_LOCK_HELD": "1"}),
            wsl_gpu_lock.gpu_job_lock("child"),
        ):
            pass
        self.assertIsNone(wsl_gpu_lock.read_lock())

    def test_assert_available_passes_when_parent_holds_lock(self) -> None:
        wsl_gpu_lock.assert_gpu_lock_available()
        wsl_gpu_lock.acquire_gpu_lock("dispatcher")
        try:
            with self.assertRaises(RuntimeError):
                wsl_gpu_lock.assert_gpu_lock_available()
            with mock.patch.dict(os.environ, {"STEPCOVNET_GPU_LOCK_HELD": "1"}):
                wsl_gpu_lock.assert_gpu_lock_available()
        finally:
            wsl_gpu_lock.release_gpu_lock("dispatcher")

    def test_ensure_gpu_job_lock_idempotent(self) -> None:
        wsl_gpu_lock.ensure_gpu_job_lock("job_a")
        try:
            wsl_gpu_lock.ensure_gpu_job_lock("job_a")
            payload = wsl_gpu_lock.read_lock()
            assert payload is not None
            self.assertEqual(payload["job"], "job_a")
        finally:
            wsl_gpu_lock._release_registered_lock()
        self.assertIsNone(wsl_gpu_lock.read_lock())

    def test_corrupt_stale_cross_platform_and_race_branches(self) -> None:
        # Corrupt / non-dict lock files are treated as unreadable.
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path.write_text("{bad json", encoding="utf-8")
        self.assertIsNone(wsl_gpu_lock.read_lock())
        self.assertFalse(wsl_gpu_lock.clear_stale_lock())
        with self.assertRaises(RuntimeError):
            wsl_gpu_lock.assert_gpu_lock_available()
        self._lock_path.write_text("[1, 2, 3]", encoding="utf-8")
        self.assertIsNone(wsl_gpu_lock.read_lock())
        self._lock_path.unlink()

        # Cross-platform pid checks (invalid pid, win32 holder on linux/win32, linux holder on win32).
        self._lock_path.write_text(
            '{"job":"old","pid":0,"platform":"linux","started_at":"t"}\n',
            encoding="utf-8",
        )
        self.assertTrue(wsl_gpu_lock.clear_stale_lock())
        self._lock_path.write_text(
            '{"job":"old","pid":99999999,"platform":"linux","started_at":"t"}\n',
            encoding="utf-8",
        )
        self.assertTrue(wsl_gpu_lock.clear_stale_lock())
        self._lock_path.write_text(
            '{"job":"win","pid":123,"platform":"win32","started_at":"t"}\n',
            encoding="utf-8",
        )
        with mock.patch.object(
            wsl_gpu, "is_windows", return_value=False, autospec=True
        ):
            self.assertFalse(wsl_gpu_lock.clear_stale_lock())
        with (
            mock.patch.object(wsl_gpu, "is_windows", return_value=True, autospec=True),
            mock.patch.object(os, "kill", side_effect=OSError("gone"), autospec=True),
        ):
            self.assertTrue(wsl_gpu_lock.clear_stale_lock())
        self._lock_path.write_text(
            '{"job":"win","pid":123,"platform":"win32","started_at":"t"}\n',
            encoding="utf-8",
        )
        with (
            mock.patch.object(wsl_gpu, "is_windows", return_value=True, autospec=True),
            mock.patch.object(os, "kill", autospec=True),
        ):
            self.assertFalse(wsl_gpu_lock.clear_stale_lock())
        self._lock_path.write_text(
            '{"job":"lin","pid":123,"platform":"linux","started_at":"t"}\n',
            encoding="utf-8",
        )
        with (
            mock.patch.object(wsl_gpu, "is_windows", return_value=True, autospec=True),
            mock.patch.object(
                wsl_gpu, "wsl_pid_is_alive", return_value=False, autospec=True
            ),
        ):
            self.assertTrue(wsl_gpu_lock.clear_stale_lock())

        # Unlink failure in clear_stale_lock returns False.
        self._lock_path.write_text(
            '{"job":"old","pid":0,"platform":"linux","started_at":"t"}\n',
            encoding="utf-8",
        )
        with mock.patch.object(
            pathlib.Path, "unlink", side_effect=OSError("busy"), autospec=True
        ):
            self.assertFalse(wsl_gpu_lock.clear_stale_lock())
        self._lock_path.unlink(missing_ok=True)

        # Force flag bypasses live lock check.
        wsl_gpu_lock.acquire_gpu_lock("holder")
        try:
            wsl_gpu_lock.assert_gpu_lock_available(force=True)
            # release_gpu_lock ignores mismatched pid / job.
            with mock.patch.object(os, "getpid", return_value=1, autospec=True):
                wsl_gpu_lock.release_gpu_lock("holder")
            self.assertTrue(self._lock_path.is_file())
            wsl_gpu_lock.release_gpu_lock("other_job")
            self.assertTrue(self._lock_path.is_file())
        finally:
            wsl_gpu_lock.release_gpu_lock("holder")
        wsl_gpu_lock.release_gpu_lock("none")

        # FileExistsError race retry (busy vs cleared) via public os.open hook.
        orig_open = os.open

        def _exists_then_busy(path: str, flags: int, *args: int) -> int:
            self._lock_path.write_text(
                f'{{"job":"racer","pid":{os.getpid()},"platform":"linux","started_at":"t"}}\n',
                encoding="utf-8",
            )
            raise FileExistsError("race")

        with (
            mock.patch.object(os, "open", side_effect=_exists_then_busy, autospec=True),
            self.assertRaises(RuntimeError),
        ):
            wsl_gpu_lock.acquire_gpu_lock("me")
        self._lock_path.unlink(missing_ok=True)

        calls = {"n": 0}

        def _race_then_succeed(path: str, flags: int, *args: int) -> int:
            calls["n"] += 1
            if calls["n"] == 1:
                raise FileExistsError("transient")
            return orig_open(path, flags, *args)

        with mock.patch.object(
            os, "open", side_effect=_race_then_succeed, autospec=True
        ):
            wsl_gpu_lock.acquire_gpu_lock("me")
        self.assertEqual(calls["n"], 2)

        # Calling registered release when no lock is registered is a safe no-op.
        wsl_gpu_lock._release_registered_lock()


def test_lock_path_resolves_under_repo_root() -> None:
    resolved = wsl_gpu_lock.lock_path()
    assert resolved.parts[-2:] == ("logs", "gpu_wsl.lock")


if __name__ == "__main__":
    unittest.main()
