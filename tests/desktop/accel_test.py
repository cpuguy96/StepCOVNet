from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

from stepcovnet.desktop import accel as desktop_accel
from stepcovnet.desktop import accel_probe


class DesktopAccelHelpersTest(unittest.TestCase):
    def setUp(self) -> None:
        desktop_accel.reset_nvidia_gpu_cache()

    def tearDown(self) -> None:
        desktop_accel.reset_nvidia_gpu_cache()

    def test_detect_nvidia_gpu_caching_and_error_handling(self) -> None:
        with (
            mock.patch.object(
                desktop_accel.shutil,
                "which",
                return_value="/usr/bin/nvidia-smi",
                autospec=True,
            ),
            mock.patch.object(
                desktop_accel.subprocess_utils,
                "run_hidden",
                return_value=subprocess.CompletedProcess(
                    args=[],
                    returncode=0,
                    stdout="\nNVIDIA GeForce RTX 2080\n",
                    stderr="",
                ),
                autospec=True,
            ) as m_run,
        ):
            self.assertEqual(
                desktop_accel.detect_nvidia_gpu(), "NVIDIA GeForce RTX 2080"
            )
            # Second call hits in-process cache without spawning nvidia-smi again.
            self.assertEqual(
                desktop_accel.detect_nvidia_gpu(), "NVIDIA GeForce RTX 2080"
            )
            self.assertEqual(m_run.call_count, 1)

        # Force refresh handles subprocess error cleanly.
        with (
            mock.patch.object(
                desktop_accel.shutil,
                "which",
                return_value="/usr/bin/nvidia-smi",
                autospec=True,
            ),
            mock.patch.object(
                desktop_accel.subprocess_utils,
                "run_hidden",
                side_effect=OSError("boom"),
                autospec=True,
            ),
        ):
            self.assertIsNone(desktop_accel.detect_nvidia_gpu(force_refresh=True))

        # Missing binary returns None; empty stdout / non-zero returns None.
        with (
            mock.patch.object(
                desktop_accel.shutil,
                "which",
                return_value="/usr/bin/nvidia-smi",
                autospec=True,
            ),
            mock.patch.object(
                desktop_accel.subprocess_utils,
                "run_hidden",
                return_value=subprocess.CompletedProcess(
                    args=[], returncode=0, stdout="   \n\n", stderr=""
                ),
                autospec=True,
            ),
        ):
            self.assertIsNone(desktop_accel.detect_nvidia_gpu(force_refresh=True))
        with (
            mock.patch.object(
                desktop_accel.shutil,
                "which",
                return_value="/usr/bin/nvidia-smi",
                autospec=True,
            ),
            mock.patch.object(
                desktop_accel.subprocess_utils,
                "run_hidden",
                return_value=subprocess.CompletedProcess(
                    args=[], returncode=1, stdout="err", stderr=""
                ),
                autospec=True,
            ),
        ):
            self.assertIsNone(desktop_accel.detect_nvidia_gpu(force_refresh=True))
        with mock.patch.object(
            desktop_accel.shutil, "which", return_value=None, autospec=True
        ):
            self.assertIsNone(desktop_accel.detect_nvidia_gpu(force_refresh=True))

    def test_portable_runtime_uv_resolution_capabilities_and_stamp_update(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self.assertFalse(desktop_accel.is_portable_runtime(root))
            self.assertFalse(desktop_accel.update_portable_stamp_backend(root, "auto"))

            (root / "app").mkdir()
            (root / "app" / "requirements-desktop.txt").write_text(
                "torch\n", encoding="utf-8"
            )
            (root / ".venv").mkdir()
            self.assertTrue(desktop_accel.is_portable_runtime(root))

            uv_name = "uv.exe" if desktop_accel.sys.platform == "win32" else "uv"
            with mock.patch.object(
                desktop_accel.shutil,
                "which",
                return_value="/usr/local/bin/uv",
                autospec=True,
            ):
                self.assertEqual(
                    desktop_accel.resolve_portable_uv_bin(root),
                    pathlib.Path("/usr/local/bin/uv").resolve(),
                )
            bundle_dir = pathlib.Path(tmp) / "msix_bundle"
            bundle_uv = bundle_dir / "bin" / uv_name
            bundle_uv.parent.mkdir(parents=True)
            bundle_uv.write_bytes(b"uv-bundle")
            with mock.patch.dict(
                desktop_accel.os.environ,
                {"STEPCOVNET_BUNDLE_ROOT": str(bundle_dir)},
                clear=False,
            ):
                self.assertEqual(
                    desktop_accel.resolve_portable_uv_bin(root),
                    bundle_uv.resolve(),
                )
            with (
                mock.patch.dict(
                    desktop_accel.os.environ,
                    {"STEPCOVNET_BUNDLE_ROOT": str(pathlib.Path(tmp) / "empty_bundle")},
                    clear=False,
                ),
                mock.patch.object(
                    desktop_accel.shutil, "which", return_value=None, autospec=True
                ),
            ):
                self.assertIsNone(desktop_accel.resolve_portable_uv_bin(root))
            uv_bin = root / "bin" / uv_name
            uv_bin.parent.mkdir()
            uv_bin.write_bytes(b"uv")
            self.assertEqual(
                desktop_accel.resolve_portable_uv_bin(root), uv_bin.resolve()
            )

            with mock.patch.object(
                desktop_accel,
                "detect_nvidia_gpu",
                return_value="NVIDIA GeForce RTX 2080",
                autospec=True,
            ):
                caps_cpu = desktop_accel.get_acceleration_capabilities(
                    root, cuda_available=False, offline_engine_installed=True
                )
                self.assertTrue(caps_cpu["offline_engine_installed"])
                self.assertFalse(caps_cpu["can_install_offline_engine"])
                self.assertTrue(caps_cpu["can_install_cuda"])
                self.assertFalse(caps_cpu["can_switch_to_cpu"])
                self.assertEqual(caps_cpu["nvidia_gpu_name"], "NVIDIA GeForce RTX 2080")

                caps_cuda = desktop_accel.get_acceleration_capabilities(
                    root, cuda_available=True, offline_engine_installed=True
                )
                self.assertFalse(caps_cuda["can_install_cuda"])
                self.assertTrue(caps_cuda["can_switch_to_cpu"])

                caps_online = desktop_accel.get_acceleration_capabilities(
                    root, cuda_available=False, offline_engine_installed=False
                )
                self.assertFalse(caps_online["offline_engine_installed"])
                self.assertTrue(caps_online["can_install_offline_engine"])
                self.assertFalse(caps_online["can_install_cuda"])
                self.assertFalse(caps_online["can_switch_to_cpu"])

            with mock.patch.object(
                importlib.util,
                "find_spec",
                return_value=object(),
                autospec=True,
            ):
                self.assertTrue(desktop_accel.is_offline_engine_installed())
            with mock.patch.object(
                importlib.util,
                "find_spec",
                return_value=None,
                autospec=True,
            ):
                self.assertFalse(desktop_accel.is_offline_engine_installed())
            with mock.patch.object(
                importlib.util,
                "find_spec",
                side_effect=ValueError("spec missing"),
                autospec=True,
            ):
                self.assertFalse(desktop_accel.is_offline_engine_installed())

            stamp = root / ".venv" / ".stepcovnet-stamp"
            stamp.write_text("nounderscore\n", encoding="ascii")
            self.assertFalse(desktop_accel.update_portable_stamp_backend(root, "auto"))

            stamp.write_text("2.1.0_py3.13_abc_def_cpu\n", encoding="ascii")
            self.assertFalse(
                desktop_accel.update_portable_stamp_backend(root, "bad backend")
            )
            self.assertFalse(
                desktop_accel.update_portable_stamp_backend(root, "../evil")
            )
            self.assertTrue(desktop_accel.update_portable_stamp_backend(root, "cu124"))
            self.assertEqual(
                stamp.read_text(encoding="ascii").strip(), "2.1.0_py3.13_abc_def_cu124"
            )
            self.assertTrue(desktop_accel.update_portable_stamp_backend(root, "auto"))
            self.assertEqual(
                stamp.read_text(encoding="ascii").strip(), "2.1.0_py3.13_abc_def_auto"
            )

            with mock.patch.object(
                pathlib.Path, "read_text", side_effect=OSError("denied"), autospec=True
            ):
                self.assertFalse(
                    desktop_accel.update_portable_stamp_backend(root, "cpu")
                )


class TorchBackendManagerTest(unittest.TestCase):
    def test_validation_posix_switch_and_windows_relaunch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            mgr = desktop_accel.TorchBackendManager(app_root=root)
            self.assertIsNone(mgr.get("unknown"))
            self.assertIsNone(mgr.subscribe("unknown"))

            with self.assertRaisesRegex(ValueError, "Unsupported acceleration"):
                mgr.start("tpu")
            with self.assertRaisesRegex(ValueError, "portable desktop installs"):
                mgr.start("cuda")

            (root / "app").mkdir()
            (root / "app" / "requirements-desktop.txt").write_text(
                "torch\n", encoding="utf-8"
            )
            (root / ".venv").mkdir()
            (root / ".venv" / ".stepcovnet-stamp").write_text(
                "2.1.0_py3.13_a_b_cpu\n", encoding="ascii"
            )

            with (
                mock.patch.object(
                    desktop_accel,
                    "resolve_portable_uv_bin",
                    return_value=None,
                    autospec=True,
                ),
                self.assertRaisesRegex(ValueError, "uv executable"),
            ):
                mgr.start("cuda")

            uv_bin = root / "bin" / "uv"
            uv_bin.parent.mkdir()
            uv_bin.write_bytes(b"uv")

            # POSIX background switch succeeds, updates stamp, prunes uv_cache,
            # and emits SSE done.
            uv_cache_dir = root / "cache" / "uv_cache"
            uv_cache_dir.mkdir(parents=True)
            (uv_cache_dir / "torch.whl").write_bytes(b"wheel-bytes")
            started = threading.Event()
            release = threading.Event()

            def _fake_uv_ok(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                started.set()
                release.wait(5.0)
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="ok", stderr=""
                )

            with (
                mock.patch.object(desktop_accel.sys, "platform", "linux"),
                mock.patch.object(
                    desktop_accel,
                    "resolve_portable_uv_bin",
                    return_value=uv_bin,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_accel.subprocess_utils,
                    "run_hidden",
                    side_effect=_fake_uv_ok,
                    autospec=True,
                ),
            ):
                snap = mgr.start("cuda")
                self.assertEqual(snap["status"], "running")
                self.assertTrue(started.wait(5.0))
                with self.assertRaisesRegex(ValueError, "already in progress"):
                    mgr.start("cpu")
                q_keep = mgr.subscribe(snap["op_id"])
                q_drop = mgr.subscribe(snap["op_id"])
                assert q_keep is not None and q_drop is not None
                mgr.unsubscribe(snap["op_id"], q_drop)
                mgr.unsubscribe("unknown-op", q_drop)
                release.set()
                events = []
                while True:
                    ev = q_keep.get(timeout=5.0)
                    if ev is None:
                        break
                    events.append(ev)
                self.assertEqual(events[-1]["status"], "done")
                self.assertTrue(events[-1]["restart_required"])
                done_snap = mgr.get(snap["op_id"])
                assert done_snap is not None
                self.assertEqual(done_snap["status"], "done")
                self.assertEqual(
                    (root / ".venv" / ".stepcovnet-stamp")
                    .read_text(encoding="ascii")
                    .strip(),
                    "2.1.0_py3.13_a_b_auto",
                )
                self.assertFalse(uv_cache_dir.exists())

            # POSIX error emits error status.
            with (
                mock.patch.object(desktop_accel.sys, "platform", "linux"),
                mock.patch.object(
                    desktop_accel,
                    "resolve_portable_uv_bin",
                    return_value=uv_bin,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_accel.subprocess_utils,
                    "run_hidden",
                    return_value=subprocess.CompletedProcess(
                        args=[], returncode=2, stdout="", stderr="network down"
                    ),
                    autospec=True,
                ),
            ):
                snap_err = mgr.start("cpu")
                q_err = mgr.subscribe(snap_err["op_id"])
                assert q_err is not None
                evs = []
                while True:
                    ev = q_err.get(timeout=5.0)
                    if ev is None:
                        break
                    evs.append(ev)
                self.assertEqual(evs[-1]["status"], "error")
                self.assertIn("network down", evs[-1]["error"])

            # Windows with first_run_setup.ps1 spawns hidden PowerShell
            # -TorchOnly -WaitPid and closes window.
            (root / "app" / "first_run_setup.ps1").write_text("# ps1", encoding="utf-8")
            closed = threading.Event()
            win_mgr = desktop_accel.TorchBackendManager(
                app_root=root, close_window_getter=lambda: closed.set
            )
            with (
                mock.patch.object(desktop_accel.sys, "platform", "win32"),
                mock.patch.dict(
                    desktop_accel.os.environ,
                    {"STEPCOVNET_BUNDLE_ROOT": str(root)},
                    clear=False,
                ),
                mock.patch.object(
                    desktop_accel,
                    "resolve_portable_uv_bin",
                    return_value=uv_bin,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_accel.subprocess, "Popen", autospec=True
                ) as m_popen,
            ):
                win_snap = win_mgr.start("cuda")
                self.assertEqual(win_snap["status"], "relaunching")
                self.assertTrue(win_snap["relaunching"])
                cmd_args = m_popen.call_args.args[0]
                popen_kw = m_popen.call_args.kwargs
                self.assertIn("-BundleRoot", cmd_args)
                self.assertIn(str(root), cmd_args)
                self.assertIn("-Gpu", cmd_args)
                self.assertIn("-TorchOnly", cmd_args)
                self.assertIn("-WaitPid", cmd_args)
                self.assertEqual(popen_kw["stdin"], subprocess.DEVNULL)
                self.assertEqual(popen_kw["stdout"], subprocess.DEVNULL)
                self.assertEqual(popen_kw["stderr"], subprocess.DEVNULL)
                self.assertTrue(popen_kw["close_fds"])
                self.assertTrue(closed.wait(3.0))
                q_win = win_mgr.subscribe(win_snap["op_id"])
                assert q_win is not None
                win_ev = q_win.get(timeout=1.0)
                assert win_ev is not None
                self.assertEqual(win_ev["status"], "relaunching")
                self.assertIsNone(q_win.get(timeout=1.0))

            # Windows relaunch with no close callback refuses cleanly instead of
            # stranding locked DLLs.
            win_mgr_nocb = desktop_accel.TorchBackendManager(app_root=root)
            with (
                mock.patch.object(desktop_accel.sys, "platform", "win32"),
                mock.patch.object(
                    desktop_accel,
                    "resolve_portable_uv_bin",
                    return_value=uv_bin,
                    autospec=True,
                ),
            ):
                with self.assertRaisesRegex(ValueError, "Launch StepCOVNet.bat --cpu"):
                    win_mgr_nocb.start("cpu")
                with self.assertRaisesRegex(
                    ValueError, "Launch StepCOVNet.bat --offline"
                ):
                    win_mgr_nocb.start("offline_cpu")
                with self.assertRaisesRegex(ValueError, "Launch StepCOVNet.bat --gpu"):
                    win_mgr_nocb.start("offline_cuda")

            # Windows updater spawn failure marks op as error so future attempts
            # aren't blocked.
            win_mgr_fail = desktop_accel.TorchBackendManager(
                app_root=root, close_window_getter=lambda: closed.set
            )
            with (
                mock.patch.object(desktop_accel.sys, "platform", "win32"),
                mock.patch.object(
                    desktop_accel,
                    "resolve_portable_uv_bin",
                    return_value=uv_bin,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_accel.subprocess,
                    "Popen",
                    side_effect=OSError("spawn failed"),
                    autospec=True,
                ),
                self.assertRaisesRegex(OSError, "spawn failed"),
            ):
                win_mgr_fail.start("cuda")
            # A subsequent retry is not blocked by the failed attempt.
            with (
                mock.patch.object(desktop_accel.sys, "platform", "win32"),
                mock.patch.object(
                    desktop_accel,
                    "resolve_portable_uv_bin",
                    return_value=uv_bin,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_accel.subprocess, "Popen", autospec=True
                ) as m_popen_retry,
            ):
                retry_snap = win_mgr_fail.start("cpu")
                self.assertEqual(retry_snap["status"], "relaunching")
                self.assertIn("-TorchOnly", m_popen_retry.call_args.args[0])

            # Windows offline_cpu installs full requirements (omits -TorchOnly).
            win_mgr_off = desktop_accel.TorchBackendManager(
                app_root=root, close_window_getter=lambda: closed.set
            )
            with (
                mock.patch.object(desktop_accel.sys, "platform", "win32"),
                mock.patch.object(
                    desktop_accel,
                    "resolve_portable_uv_bin",
                    return_value=uv_bin,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_accel.subprocess, "Popen", autospec=True
                ) as m_popen_off,
            ):
                off_snap = win_mgr_off.start("offline_cpu")
                self.assertEqual(off_snap["status"], "relaunching")
                off_cmd = m_popen_off.call_args.args[0]
                self.assertIn("-Cpu", off_cmd)
                self.assertNotIn("-TorchOnly", off_cmd)

            # macOS offline_cpu uses --torch-backend auto, skips
            # --reinstall-package, and completes with restart_required=False so
            # offline mode works immediately.
            darwin_cmds: list[list[str]] = []

            def _fake_darwin_uv(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                darwin_cmds.append(list(cmd))
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="ok", stderr=""
                )

            darwin_mgr = desktop_accel.TorchBackendManager(app_root=root)
            with (
                mock.patch.object(desktop_accel.sys, "platform", "darwin"),
                mock.patch.object(
                    desktop_accel,
                    "resolve_portable_uv_bin",
                    return_value=uv_bin,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_accel.subprocess_utils,
                    "run_hidden",
                    side_effect=_fake_darwin_uv,
                    autospec=True,
                ),
            ):
                d_snap = darwin_mgr.start("offline_cpu")
                q_d = darwin_mgr.subscribe(d_snap["op_id"])
                assert q_d is not None
                d_evs = []
                while (ev := q_d.get(timeout=5.0)) is not None:
                    d_evs.append(ev)
                self.assertEqual(d_evs[-1]["status"], "done")
                self.assertFalse(d_evs[-1]["restart_required"])
                self.assertEqual(len(darwin_cmds), 1)
                self.assertIn("auto", darwin_cmds[0])
                self.assertNotIn("--reinstall-package", darwin_cmds[0])

    def test_accel_probe_submodule_facade_parity(self) -> None:
        self.assertIs(desktop_accel.detect_nvidia_gpu, accel_probe.detect_nvidia_gpu)
        self.assertIs(
            desktop_accel.reset_nvidia_gpu_cache, accel_probe.reset_nvidia_gpu_cache
        )
        self.assertIs(
            desktop_accel.resolve_portable_uv_bin, accel_probe.resolve_portable_uv_bin
        )
        self.assertIs(
            desktop_accel.resolve_bundled_python_bin,
            accel_probe.resolve_bundled_python_bin,
        )
        self.assertIs(
            desktop_accel.is_offline_engine_installed,
            accel_probe.is_offline_engine_installed,
        )
        self.assertIs(
            desktop_accel.is_portable_runtime, accel_probe.is_portable_runtime
        )
        self.assertIs(
            desktop_accel.update_portable_stamp_backend,
            accel_probe.update_portable_stamp_backend,
        )
        self.assertIs(
            desktop_accel._write_portable_stamp,
            accel_probe.write_portable_stamp,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self.assertEqual(accel_probe.load_bundle_manifest(root), {})
            self.assertEqual(accel_probe.read_portable_stamp(root), "")
            self.assertTrue(accel_probe.write_portable_stamp(root, "s1", "auto"))
            self.assertEqual(accel_probe.read_portable_stamp(root), "s1_auto")
            self.assertTrue(
                accel_probe.needs_fresh_overlay_venv(
                    root,
                    venv_py=root / ".venv" / "bin" / "python",
                    manifest_stamp_id="s1",
                )
            )


if __name__ == "__main__":
    unittest.main()
