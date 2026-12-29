import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import torch

from stepcovnet.core import wsl_gpu, wsl_gpu_lock


class WslGpuTest(unittest.TestCase):
    def test_nvidia_library_dirs_empty_when_venv_missing(self):
        missing = wsl_gpu.nvidia_library_dirs(pathlib.Path("/nonexistent/venv"))
        self.assertEqual(missing, [])

    def test_apply_gpu_library_path_prepends_dirs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            lib_dir = (
                pathlib.Path(tmpdir)
                / "lib"
                / "python3.13"
                / "site-packages"
                / "nvidia"
                / "cudnn"
                / "lib"
            )
            lib_dir.mkdir(parents=True)
            os.environ.pop("LD_LIBRARY_PATH", None)
            applied = wsl_gpu.apply_gpu_library_path(pathlib.Path(tmpdir))
            self.assertTrue(applied)
            self.assertIn(str(lib_dir), os.environ["LD_LIBRARY_PATH"])

    def test_reexec_skips_when_gpu_env_marker_set(self):
        with (
            mock.patch.object(
                wsl_gpu, "is_running_in_wsl", return_value=True, autospec=True
            ),
            mock.patch.object(wsl_gpu, "find_repo_root", autospec=True) as find_root,
            mock.patch.dict(os.environ, {"STEPCOVNET_WSL_GPU_ENV": "1"}),
            mock.patch.object(wsl_gpu.os, "execvp", autospec=True) as execvp,
        ):
            find_root.return_value = pathlib.Path("/repo")
            wsl_gpu.reexec_with_gpu_env_if_needed(["/repo/script.py"])
            execvp.assert_not_called()

    def test_require_pytorch_gpu_exits_in_wsl_when_no_device(self):
        with (
            mock.patch.object(
                wsl_gpu, "is_running_in_wsl", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "is_available",
                return_value=False,
                autospec=True,
            ),
            self.assertRaises(SystemExit),
        ):
            wsl_gpu.require_pytorch_gpu()

    def test_wsl_gpu_compute_busy_when_active_apps(self):
        with mock.patch.object(
            wsl_gpu,
            "active_wsl_gpu_compute_apps",
            return_value=[(17, "python", "620 MiB")],
            autospec=True,
        ):
            self.assertTrue(wsl_gpu.wsl_gpu_compute_busy())

    def test_active_compute_apps_skip_dead_pids(self):
        with (
            mock.patch.object(
                wsl_gpu,
                "list_wsl_gpu_compute_apps",
                return_value=[(99, "python", "100 MiB")],
                autospec=True,
            ),
            mock.patch.object(
                wsl_gpu, "wsl_pid_is_alive", return_value=False, autospec=True
            ),
        ):
            self.assertEqual(wsl_gpu.active_wsl_gpu_compute_apps(), [])

    def test_assert_wsl_gpu_free_raises_when_training_script_running(self):
        with (
            mock.patch.object(wsl_gpu_lock, "assert_gpu_lock_available", autospec=True),
            mock.patch.object(
                wsl_gpu,
                "list_wsl_training_pids",
                return_value=[6973],
                autospec=True,
            ),
            self.assertRaisesRegex(RuntimeError, "WSL AR training already running"),
        ):
            wsl_gpu.assert_wsl_gpu_free_for_training()

    def test_assert_wsl_gpu_free_raises_when_busy(self):
        with (
            mock.patch.object(wsl_gpu_lock, "assert_gpu_lock_available", autospec=True),
            mock.patch.object(
                wsl_gpu,
                "list_wsl_training_pids",
                return_value=[],
                autospec=True,
            ),
            mock.patch.object(
                wsl_gpu,
                "active_wsl_gpu_compute_apps",
                return_value=[(17, "python", "620 MiB")],
                autospec=True,
            ),
            self.assertRaisesRegex(RuntimeError, r"python:17 \(620 MiB\)"),
        ):
            wsl_gpu.assert_wsl_gpu_free_for_training()

    def test_platform_and_path_translation_helpers(self):
        with (
            mock.patch.dict(os.environ, {"STEPCOVNET_IN_WSL": "0"}),
            mock.patch.object(sys, "platform", "win32"),
        ):
            self.assertTrue(wsl_gpu.is_windows())
            self.assertFalse(wsl_gpu.is_running_in_wsl())

        with mock.patch.dict(os.environ, {"STEPCOVNET_IN_WSL": "1"}):
            self.assertTrue(wsl_gpu.is_running_in_wsl())

        with (
            mock.patch.dict(os.environ, {"STEPCOVNET_IN_WSL": "0"}),
            mock.patch.object(sys, "platform", "linux"),
            mock.patch.object(
                pathlib.Path, "open", side_effect=OSError("nope"), autospec=True
            ),
        ):
            self.assertFalse(wsl_gpu.is_running_in_wsl())
        # Reading /proc/version on Linux exercises the read+lower line directly.
        with (
            mock.patch.dict(os.environ, {"STEPCOVNET_IN_WSL": "0"}),
            mock.patch.object(sys, "platform", "linux"),
        ):
            self.assertIsInstance(wsl_gpu.is_running_in_wsl(), bool)

        # wsl_gpu_available branches.
        with mock.patch.object(
            wsl_gpu, "is_windows", return_value=False, autospec=True
        ):
            self.assertFalse(wsl_gpu.wsl_gpu_available())
        with (
            mock.patch.object(wsl_gpu, "is_windows", return_value=True, autospec=True),
            mock.patch.object(
                subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, stdout="GPU 0: RTX"),
                autospec=True,
            ),
        ):
            self.assertTrue(wsl_gpu.wsl_gpu_available())
        with (
            mock.patch.object(wsl_gpu, "is_windows", return_value=True, autospec=True),
            mock.patch.object(
                subprocess, "run", side_effect=OSError("no wsl"), autospec=True
            ),
        ):
            self.assertFalse(wsl_gpu.wsl_gpu_available())

        # find_repo_root from a file and missing pyproject.toml.
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            (root / "pyproject.toml").write_text("", encoding="utf-8")
            sub = root / "a" / "f.py"
            sub.parent.mkdir()
            sub.write_text("", encoding="utf-8")
            self.assertEqual(wsl_gpu.find_repo_root(str(sub)), root.resolve())
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            self.assertRaises(RuntimeError),
        ):
            wsl_gpu.find_repo_root(tmpdir)

        # Windows/WSL path translation and argv helpers.
        self.assertEqual(
            wsl_gpu.windows_path_to_wsl(r'"C:\Users\me\f.py"'), "/mnt/c/Users/me/f.py"
        )
        self.assertEqual(wsl_gpu.windows_path_to_wsl("D:rel\\path"), "/mnt/d/rel/path")
        self.assertEqual(wsl_gpu.windows_path_to_wsl("a\\b"), "a/b")
        self.assertEqual(
            wsl_gpu.translate_arg_for_wsl(r"--cfg=C:\a\b.json"), "--cfg=/mnt/c/a/b.json"
        )
        self.assertEqual(wsl_gpu.translate_arg_for_wsl(r"C:\x"), "/mnt/c/x")
        self.assertEqual(wsl_gpu.translate_arg_for_wsl(r"a\b"), "a/b")
        self.assertEqual(wsl_gpu.translate_arg_for_wsl("--flag"), "--flag")
        self.assertEqual(wsl_gpu.translate_argv_for_wsl([]), [])
        self.assertEqual(
            wsl_gpu.translate_argv_for_wsl(["s.py", r"C:\x"]), ["s.py", "/mnt/c/x"]
        )
        self.assertEqual(wsl_gpu.parse_device_from_argv(None), "cpu")
        self.assertEqual(wsl_gpu.parse_device_from_argv(["--other", "x"]), "cpu")
        self.assertEqual(wsl_gpu.parse_device_from_argv(["--device", "CUDA"]), "cuda")
        self.assertEqual(wsl_gpu.parse_device_from_argv(["--device=cuda:0"]), "cuda:0")
        self.assertTrue(wsl_gpu.device_requests_gpu("cuda:0"))
        self.assertFalse(wsl_gpu.device_requests_gpu("cpu"))
        with mock.patch.dict(os.environ, {"STEPCOVNET_NO_WSL": "1"}):
            self.assertTrue(wsl_gpu.wsl_disabled())
        with mock.patch.dict(os.environ, {"WSL_VENV": "/custom/venv"}):
            self.assertEqual(wsl_gpu.default_wsl_venv(), pathlib.Path("/custom/venv"))
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                wsl_gpu.default_wsl_venv(), pathlib.Path.home() / "stepcovnet-venv-wsl"
            )

    def test_nvidia_libs_reexec_and_require_gpu_branches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            (root / "file.txt").write_text("", encoding="utf-8")
            (root / "pkg" / "nvidia" / "cublas" / "lib").mkdir(parents=True)
            (root / "pkg" / "nvidia" / "other").mkdir(parents=True)
            dirs = wsl_gpu.nvidia_library_dirs(root)
            self.assertEqual(len(dirs), 1)
            with mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": "/existing"}):
                self.assertTrue(wsl_gpu.apply_gpu_library_path(root))
                self.assertTrue(os.environ["LD_LIBRARY_PATH"].endswith(":/existing"))
            self.assertFalse(wsl_gpu.apply_gpu_library_path(root / "missing"))

            # reexec runs execvp when gpu_env exists, skips when missing.
            with (
                mock.patch.object(
                    wsl_gpu, "is_running_in_wsl", return_value=True, autospec=True
                ),
                mock.patch.dict(os.environ, {"STEPCOVNET_WSL_GPU_ENV": "0"}),
                mock.patch.object(
                    wsl_gpu, "find_repo_root", return_value=root, autospec=True
                ),
                mock.patch.object(wsl_gpu.os, "execvp", autospec=True) as mock_exec,
            ):
                wsl_gpu.reexec_with_gpu_env_if_needed([str(root / "s.py")])
                mock_exec.assert_not_called()
                (root / "scripts").mkdir()
                (root / "scripts" / "wsl_gpu_env.sh").write_text("", encoding="utf-8")
                wsl_gpu.reexec_with_gpu_env_if_needed([str(root / "s.py")])
                mock_exec.assert_called_once()

        # require_pytorch_gpu with CUDA available vs non-WSL CPU warning.
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda, "device_count", return_value=1, autospec=True
            ),
            mock.patch.object(
                torch.cuda, "get_device_name", return_value="RTX", autospec=True
            ),
        ):
            wsl_gpu.require_pytorch_gpu()
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=False, autospec=True
            ),
            mock.patch.object(
                wsl_gpu, "is_running_in_wsl", return_value=False, autospec=True
            ),
        ):
            wsl_gpu.require_pytorch_gpu()

    def test_dispatch_queries_bootstrap_and_guards(self):
        with (
            mock.patch.object(
                wsl_gpu,
                "find_repo_root",
                return_value=pathlib.Path("C:/repo"),
                autospec=True,
            ),
            mock.patch.object(
                subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, stdout=""),
                autospec=True,
            ),
        ):
            rc = wsl_gpu.run_script_in_wsl(
                "scripts/x.py", ["scripts/x.py", "--a", "1"], lock_held=True
            )
            self.assertEqual(rc, 0)

        # maybe_dispatch_for_mert_extract & maybe_dispatch_for_training.
        with mock.patch.object(
            wsl_gpu, "wsl_disabled", return_value=True, autospec=True
        ):
            self.assertFalse(
                wsl_gpu.maybe_dispatch_for_mert_extract(
                    "s.py", ["s.py", "--device=cuda"]
                )
            )
            self.assertFalse(wsl_gpu.maybe_dispatch_for_training("s.py", ["s.py"]))
        with (
            mock.patch.object(
                wsl_gpu, "wsl_disabled", return_value=False, autospec=True
            ),
            mock.patch.object(
                wsl_gpu, "is_running_in_wsl", return_value=False, autospec=True
            ),
            mock.patch.object(wsl_gpu, "is_windows", return_value=True, autospec=True),
        ):
            self.assertFalse(
                wsl_gpu.maybe_dispatch_for_mert_extract(
                    "s.py", ["s.py", "--device=cpu"]
                )
            )
            with (
                mock.patch.object(
                    wsl_gpu, "wsl_gpu_available", return_value=False, autospec=True
                ),
                self.assertRaises(SystemExit),
            ):
                wsl_gpu.maybe_dispatch_for_mert_extract(
                    "s.py", ["s.py", "--device=cuda"]
                )
            with mock.patch.object(
                wsl_gpu, "wsl_gpu_available", return_value=False, autospec=True
            ):
                self.assertFalse(wsl_gpu.maybe_dispatch_for_training("s.py", ["s.py"]))
            with (
                mock.patch.object(
                    wsl_gpu, "wsl_gpu_available", return_value=True, autospec=True
                ),
                mock.patch.object(
                    wsl_gpu_lock, "assert_gpu_lock_available", autospec=True
                ),
                mock.patch.object(
                    wsl_gpu, "assert_wsl_gpu_free_for_training", autospec=True
                ),
                mock.patch.object(wsl_gpu_lock, "acquire_gpu_lock", autospec=True),
                mock.patch.object(wsl_gpu_lock, "release_gpu_lock", autospec=True),
                mock.patch.object(
                    wsl_gpu, "run_script_in_wsl", return_value=0, autospec=True
                ),
            ):
                with self.assertRaises(SystemExit):
                    wsl_gpu.maybe_dispatch_for_mert_extract(
                        "s.py", ["s.py", "--device=cuda"]
                    )
                with self.assertRaises(SystemExit):
                    wsl_gpu.maybe_dispatch_for_training("s.py", ["s.py"])

        # Query helpers (windows + linux paths, compute apps, training pids).
        self.assertFalse(wsl_gpu.wsl_pid_is_alive(0))
        with (
            mock.patch.object(wsl_gpu, "is_windows", return_value=True, autospec=True),
            mock.patch.object(
                subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    [], 0, stdout="\n[N/A],x,1\n123,python,500 MiB\nbad,x,1\nshort\n"
                ),
                autospec=True,
            ),
        ):
            self.assertEqual(
                wsl_gpu.list_wsl_gpu_compute_apps(), [(123, "python", "500 MiB")]
            )
            self.assertTrue(wsl_gpu.wsl_pid_is_alive(123))
        with (
            mock.patch.object(wsl_gpu, "is_windows", return_value=False, autospec=True),
            mock.patch.object(
                subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 1, stdout=""),
                autospec=True,
            ),
        ):
            self.assertEqual(wsl_gpu.list_wsl_gpu_compute_apps(), [])
            self.assertEqual(wsl_gpu.list_wsl_training_pids(), [])
        with (
            mock.patch.object(wsl_gpu, "is_windows", return_value=True, autospec=True),
            mock.patch.object(
                subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, stdout="42 junk 7\n"),
                autospec=True,
            ),
        ):
            self.assertEqual(wsl_gpu.list_wsl_training_pids(), [42, 7])
        with mock.patch.object(
            wsl_gpu, "wsl_gpu_compute_busy", return_value=False, autospec=True
        ):
            self.assertFalse(wsl_gpu.wsl_gpu_training_busy())
        with (
            mock.patch.object(wsl_gpu_lock, "assert_gpu_lock_available", autospec=True),
            mock.patch.object(
                wsl_gpu, "list_wsl_training_pids", return_value=[], autospec=True
            ),
            mock.patch.object(
                wsl_gpu, "wsl_gpu_compute_busy", return_value=False, autospec=True
            ),
        ):
            wsl_gpu.assert_wsl_gpu_free_for_training(force=True)
            wsl_gpu.assert_wsl_gpu_free_for_training(force=False)
        # Format empty active_wsl_gpu_compute_apps returns "none".
        with (
            mock.patch.object(wsl_gpu_lock, "assert_gpu_lock_available", autospec=True),
            mock.patch.object(
                wsl_gpu, "list_wsl_training_pids", return_value=[], autospec=True
            ),
            mock.patch.object(
                wsl_gpu, "wsl_gpu_compute_busy", return_value=True, autospec=True
            ),
            mock.patch.object(
                wsl_gpu, "active_wsl_gpu_compute_apps", return_value=[], autospec=True
            ),
            self.assertRaisesRegex(RuntimeError, "none"),
        ):
            wsl_gpu.assert_wsl_gpu_free_for_training(force=False)

        # job_name_from_script, bootstrap_gpu_script, and guard helpers.
        with mock.patch.object(sys, "argv", ["scripts/foo.py"]):
            self.assertTrue(wsl_gpu.job_name_from_script().endswith("foo.py"))
        with mock.patch.object(
            wsl_gpu,
            "find_repo_root",
            side_effect=RuntimeError("no root"),
            autospec=True,
        ):
            self.assertEqual(wsl_gpu.job_name_from_script("/tmp/bar.py"), "bar.py")
        with (
            mock.patch.object(
                wsl_gpu, "wsl_disabled", return_value=False, autospec=True
            ),
            mock.patch.object(wsl_gpu, "is_windows", return_value=True, autospec=True),
            mock.patch.object(
                wsl_gpu, "is_running_in_wsl", return_value=False, autospec=True
            ),
            mock.patch.object(
                wsl_gpu, "maybe_dispatch_for_mert_extract", autospec=True
            ) as mock_mert,
            mock.patch.object(wsl_gpu, "reexec_with_gpu_env_if_needed", autospec=True),
        ):
            wsl_gpu.bootstrap_gpu_script("scripts/m.py", dispatch="mert")
            mock_mert.assert_called_once()
        with (
            mock.patch.object(
                wsl_gpu, "wsl_disabled", return_value=False, autospec=True
            ),
            mock.patch.object(wsl_gpu, "is_windows", return_value=True, autospec=True),
            mock.patch.object(
                wsl_gpu, "is_running_in_wsl", return_value=False, autospec=True
            ),
            mock.patch.object(
                wsl_gpu, "wsl_gpu_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                wsl_gpu, "maybe_dispatch_for_training", autospec=True
            ) as mock_tr,
            mock.patch.object(wsl_gpu, "reexec_with_gpu_env_if_needed", autospec=True),
        ):
            wsl_gpu.bootstrap_gpu_script("scripts/t.py", dispatch="training")
            mock_tr.assert_called_once()
        # Explicit argv + linux skip + win32 without GPU skip.
        with (
            mock.patch.object(wsl_gpu, "is_windows", return_value=False, autospec=True),
            mock.patch.object(wsl_gpu, "reexec_with_gpu_env_if_needed", autospec=True),
        ):
            wsl_gpu.bootstrap_gpu_script("scripts/t.py", argv=["scripts/t.py"])
        with (
            mock.patch.object(
                wsl_gpu, "wsl_disabled", return_value=False, autospec=True
            ),
            mock.patch.object(wsl_gpu, "is_windows", return_value=True, autospec=True),
            mock.patch.object(
                wsl_gpu, "is_running_in_wsl", return_value=False, autospec=True
            ),
            mock.patch.object(
                wsl_gpu, "wsl_gpu_available", return_value=False, autospec=True
            ),
            mock.patch.object(wsl_gpu, "reexec_with_gpu_env_if_needed", autospec=True),
        ):
            wsl_gpu.bootstrap_gpu_script(
                "scripts/t.py", argv=["scripts/t.py"], dispatch="training"
            )
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=False, autospec=True
            ),
            mock.patch.object(
                wsl_gpu_lock, "ensure_gpu_job_lock", autospec=True
            ) as mock_lock_off,
        ):
            wsl_gpu.guard_pytorch_gpu_job("scripts/t.py")
            mock_lock_off.assert_not_called()
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                wsl_gpu_lock, "ensure_gpu_job_lock", autospec=True
            ) as mock_lock,
        ):
            wsl_gpu.guard_pytorch_gpu_job("scripts/t.py")
            wsl_gpu.guard_gpu_device_job("cuda:0", "scripts/t.py")
            wsl_gpu.guard_gpu_device_job("cpu", "scripts/t.py")
            self.assertEqual(mock_lock.call_count, 2)


if __name__ == "__main__":
    unittest.main()
