from __future__ import annotations

import subprocess
import unittest
from unittest import mock

from stepcovnet.core import subprocess_utils, wsl_gpu


class SubprocessUtilsTest(unittest.TestCase):
    def test_windows_no_window_kwargs_by_platform(self) -> None:
        with mock.patch.object(subprocess_utils.sys, "platform", "win32"):
            self.assertEqual(
                subprocess_utils.windows_no_window_kwargs(),
                {"creationflags": subprocess_utils.CREATE_NO_WINDOW},
            )
            self.assertEqual(subprocess_utils.CREATE_NO_WINDOW, 0x08000000)

        with mock.patch.object(subprocess_utils.sys, "platform", "linux"):
            self.assertEqual(subprocess_utils.windows_no_window_kwargs(), {})

        with mock.patch.object(subprocess_utils.sys, "platform", "darwin"):
            self.assertEqual(subprocess_utils.windows_no_window_kwargs(), {})

    def test_run_hidden_merges_flags_on_windows_and_passthrough_on_posix(self) -> None:
        sentinel = subprocess.CompletedProcess(
            args=["echo", "ok"], returncode=0, stdout="ok", stderr=""
        )
        with (
            mock.patch.object(subprocess_utils.sys, "platform", "win32"),
            mock.patch.object(
                subprocess_utils.subprocess,
                "run",
                return_value=sentinel,
                autospec=True,
            ) as mock_run,
        ):
            res = subprocess_utils.run_hidden(
                ["echo", "ok"],
                capture_output=True,
                text=True,
                check=False,
                creationflags=0x00000200,
            )
            self.assertIs(res, sentinel)
            mock_run.assert_called_once_with(
                ["echo", "ok"],
                capture_output=True,
                text=True,
                check=False,
                creationflags=0x00000200 | subprocess_utils.CREATE_NO_WINDOW,
            )

        with (
            mock.patch.object(subprocess_utils.sys, "platform", "linux"),
            mock.patch.object(
                subprocess_utils.subprocess,
                "run",
                return_value=sentinel,
                autospec=True,
            ) as mock_run_posix,
        ):
            res_posix = subprocess_utils.run_hidden(
                ["echo", "ok"], capture_output=True, check=False
            )
            self.assertIs(res_posix, sentinel)
            mock_run_posix.assert_called_once_with(
                ["echo", "ok"], capture_output=True, check=False
            )

    def test_wsl_gpu_probes_pass_no_window_kwargs_on_windows(self) -> None:
        expected_flag = subprocess_utils.CREATE_NO_WINDOW
        with (
            mock.patch.object(subprocess_utils.sys, "platform", "win32"),
            mock.patch.object(wsl_gpu, "is_windows", return_value=True, autospec=True),
            mock.patch.object(
                wsl_gpu.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    args=[], returncode=0, stdout="GPU 0: RTX\n"
                ),
                autospec=True,
            ) as mock_run,
        ):
            self.assertTrue(wsl_gpu.wsl_gpu_available())
            self.assertEqual(mock_run.call_args.kwargs["creationflags"], expected_flag)

            mock_run.reset_mock()
            self.assertTrue(wsl_gpu.wsl_pid_is_alive(42))
            self.assertEqual(mock_run.call_args.kwargs["creationflags"], expected_flag)

        with (
            mock.patch.object(subprocess_utils.sys, "platform", "linux"),
            mock.patch.object(wsl_gpu, "is_windows", return_value=False, autospec=True),
            mock.patch.object(
                wsl_gpu.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    args=[], returncode=0, stdout=""
                ),
                autospec=True,
            ) as mock_run_linux,
        ):
            self.assertTrue(wsl_gpu.wsl_pid_is_alive(42))
            self.assertNotIn("creationflags", mock_run_linux.call_args.kwargs)
