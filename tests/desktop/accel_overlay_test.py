from __future__ import annotations

import pathlib
import subprocess
import tempfile
import threading
import unittest
from typing import Any
from unittest import mock

from stepcovnet.desktop import accel as desktop_accel


class TorchBackendManagerOverlayTest(unittest.TestCase):
    def test_bundled_appimage_cuda_overlay_and_cpu_revert(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            bundle = tmp_p / "bundle"
            bundled_py = bundle / "usr" / "python" / "bin" / "python3"
            bundled_py.parent.mkdir(parents=True)
            bundled_py.write_bytes(b"py")
            uv_bin = bundle / "bin" / "uv"
            uv_bin.parent.mkdir(parents=True)
            uv_bin.write_bytes(b"uv")

            root = tmp_p / "data"
            (root / "app").mkdir(parents=True)
            (root / "app" / "requirements-desktop.txt").write_text(
                "torch\n", encoding="utf-8"
            )
            (root / "app" / "stepcovnet-2.1.0-py3-none-any.whl").write_bytes(b"whl")
            (root / "app" / "bundle_manifest.json").write_text(
                '{"python_version": "3.13", '
                '"wheel_filename": "stepcovnet-2.1.0-py3-none-any.whl", '
                '"stamp_id": "2.1.0_py3.13_abc_def"}\n',
                encoding="utf-8",
            )

            with mock.patch.dict(
                desktop_accel.os.environ,
                {"STEPCOVNET_BUNDLE_ROOT": str(bundle)},
                clear=False,
            ):
                self.assertEqual(
                    desktop_accel.resolve_bundled_python_bin(), bundled_py.resolve()
                )
                self.assertTrue(desktop_accel.is_portable_runtime(root))

                # First-time CUDA opt-in creates persistent Python + .venv overlay.
                observed_cmds: list[list[str]] = []

                def _fake_uv_steps(
                    cmd: list[str], **_kw: object
                ) -> subprocess.CompletedProcess[str]:
                    observed_cmds.append(list(cmd))
                    if len(cmd) >= 3 and cmd[1] == "venv":
                        vpy = pathlib.Path(cmd[2]) / "bin" / "python"
                        vpy.parent.mkdir(parents=True, exist_ok=True)
                        vpy.write_bytes(b"vpy")
                    return subprocess.CompletedProcess(
                        args=cmd, returncode=0, stdout="ok", stderr=""
                    )

                mgr = desktop_accel.TorchBackendManager(app_root=root)
                with (
                    mock.patch.object(desktop_accel.sys, "platform", "linux"),
                    mock.patch.object(
                        desktop_accel.subprocess_utils,
                        "run_hidden",
                        side_effect=_fake_uv_steps,
                        autospec=True,
                    ),
                ):
                    snap = mgr.start("cuda")
                    q = mgr.subscribe(snap["op_id"])
                    assert q is not None
                    evs = []
                    while (ev := q.get(timeout=5.0)) is not None:
                        evs.append(ev)
                    self.assertEqual(evs[-1]["status"], "done")
                    self.assertEqual(len(observed_cmds), 4)
                    self.assertEqual(
                        observed_cmds[0][1:4], ["python", "install", "3.13"]
                    )
                    self.assertEqual(observed_cmds[1][1], "venv")
                    self.assertIn("--torch-backend", observed_cmds[2])
                    self.assertIn("--no-deps", observed_cmds[3])
                    stamp = root / ".venv" / ".stepcovnet-stamp"
                    self.assertEqual(
                        stamp.read_text(encoding="ascii").strip(),
                        "2.1.0_py3.13_abc_def_auto",
                    )

                    # Post-upgrade stale .venv (older stamp_id prefix) must trigger
                    # fresh overlay rebuild. Also verify BOTH early AND late
                    # subscribers wait until on_finish completes (and a raising
                    # on_finish never flips terminal status from done to error).
                    stamp.write_text("1.9.0_py3.13_old_old_auto\n", encoding="ascii")
                    observed_cmds.clear()
                    overlay_finishes: list[dict[str, object]] = []
                    cb_entered = threading.Event()
                    cb_release = threading.Event()
                    cb_done_event = threading.Event()

                    def _on_overlay_done(payload: dict[str, object]) -> None:
                        overlay_finishes.append(payload)
                        cb_entered.set()
                        cb_release.wait(5.0)
                        cb_done_event.set()
                        raise RuntimeError("callback hiccup should not flip done")

                    snap_upg = mgr.start("offline_cuda", on_finish=_on_overlay_done)
                    q_upg = mgr.subscribe(snap_upg["op_id"])
                    assert q_upg is not None
                    self.assertTrue(cb_entered.wait(5.0))
                    # Late subscriber joining while on_finish is still running must see
                    # "running" first (not premature "done") until cb_release fires.
                    q_late = mgr.subscribe(snap_upg["op_id"])
                    assert q_late is not None
                    first_late = q_late.get(timeout=5.0)
                    assert first_late is not None
                    self.assertEqual(first_late["status"], "running")
                    cb_release.set()

                    upg_evs = []
                    while (ev := q_upg.get(timeout=5.0)) is not None:
                        if ev["status"] == "done":
                            self.assertTrue(cb_done_event.is_set())
                        upg_evs.append(ev)
                    late_evs = [first_late]
                    while (ev := q_late.get(timeout=5.0)) is not None:
                        if ev["status"] == "done":
                            self.assertTrue(cb_done_event.is_set())
                        late_evs.append(ev)
                    self.assertEqual(late_evs[-1]["status"], "done")
                    final_snap = mgr.get(snap_upg["op_id"])
                    assert final_snap is not None
                    self.assertEqual(final_snap["status"], "done")
                    self.assertEqual(upg_evs[-1]["status"], "done")
                    self.assertTrue(upg_evs[-1]["restart_required"])
                    self.assertIn("restart StepCOVNet", upg_evs[-1]["message"])
                    self.assertEqual(len(overlay_finishes), 1)
                    self.assertEqual(overlay_finishes[0]["status"], "done")
                    self.assertEqual(len(observed_cmds), 4)
                    self.assertEqual(
                        stamp.read_text(encoding="ascii").strip(),
                        "2.1.0_py3.13_abc_def_auto",
                    )

                    # Switching back to CPU from bundled AppImage only flips stamp
                    # to cpu (0 uv calls).
                    observed_cmds.clear()
                    snap_cpu = mgr.start("cpu")
                    q_cpu = mgr.subscribe(snap_cpu["op_id"])
                    assert q_cpu is not None
                    cpu_evs = []
                    while (ev := q_cpu.get(timeout=5.0)) is not None:
                        cpu_evs.append(ev)
                    self.assertEqual(cpu_evs[-1]["status"], "done")
                    self.assertEqual(observed_cmds, [])
                    self.assertEqual(
                        stamp.read_text(encoding="ascii").strip(),
                        "2.1.0_py3.13_abc_def_cpu",
                    )

                    # Switching to CPU when stamp was missing still writes manifest
                    # stamp.
                    stamp.unlink()
                    snap_cpu2 = mgr.start("cpu")
                    q_cpu2 = mgr.subscribe(snap_cpu2["op_id"])
                    assert q_cpu2 is not None
                    while q_cpu2.get(timeout=5.0) is not None:
                        pass
                    self.assertEqual(
                        stamp.read_text(encoding="ascii").strip(),
                        "2.1.0_py3.13_abc_def_cpu",
                    )

                    # CPU switch surfaces error if writing stamp fails on read-only FS.
                    with mock.patch.object(
                        pathlib.Path,
                        "write_text",
                        side_effect=OSError("read-only"),
                        autospec=True,
                    ):
                        snap_cpu_err = mgr.start("cpu")
                        q_cpu_err = mgr.subscribe(snap_cpu_err["op_id"])
                        assert q_cpu_err is not None
                        err_evs = []
                        while (ev := q_cpu_err.get(timeout=5.0)) is not None:
                            err_evs.append(ev)
                    self.assertEqual(err_evs[-1]["status"], "error")

                # Missing manifest with corrupt stamp, valid stamp, and missing
                # stamp on CPU switch.
                root_absent = tmp_p / "data_absent_manifest"
                (root_absent / "app").mkdir(parents=True)
                (root_absent / "app" / "requirements-desktop.txt").write_text(
                    "torch\n", encoding="utf-8"
                )
                (root_absent / ".venv").mkdir()
                corrupt_stamp = root_absent / ".venv" / ".stepcovnet-stamp"
                corrupt_stamp.write_text("nounderscore\n", encoding="ascii")
                mgr_absent = desktop_accel.TorchBackendManager(app_root=root_absent)
                with mock.patch.object(desktop_accel.sys, "platform", "linux"):
                    snap_abs = mgr_absent.start("cpu")
                    q_abs = mgr_absent.subscribe(snap_abs["op_id"])
                    assert q_abs is not None
                    while q_abs.get(timeout=5.0) is not None:
                        pass
                    self.assertFalse(corrupt_stamp.exists())

                    # Missing stamp + missing manifest completes cleanly without
                    # unlinking.
                    snap_abs2 = mgr_absent.start("cpu")
                    q_abs2 = mgr_absent.subscribe(snap_abs2["op_id"])
                    assert q_abs2 is not None
                    while q_abs2.get(timeout=5.0) is not None:
                        pass

                    # Valid stamp + missing manifest updates stamp backend in place.
                    corrupt_stamp.write_text("legacy_auto\n", encoding="ascii")
                    snap_abs3 = mgr_absent.start("cpu")
                    q_abs3 = mgr_absent.subscribe(snap_abs3["op_id"])
                    assert q_abs3 is not None
                    while q_abs3.get(timeout=5.0) is not None:
                        pass
                    self.assertEqual(
                        corrupt_stamp.read_text(encoding="ascii").strip(), "legacy_cpu"
                    )

                # Missing stamp with existing venv + valid manifest triggers fresh
                # overlay rebuild.
                stamp.unlink(missing_ok=True)
                observed_cmds.clear()
                with (
                    mock.patch.object(desktop_accel.sys, "platform", "linux"),
                    mock.patch.object(
                        desktop_accel.subprocess_utils,
                        "run_hidden",
                        side_effect=_fake_uv_steps,
                        autospec=True,
                    ),
                ):
                    snap_nostamp = mgr.start("cuda")
                    q_ns = mgr.subscribe(snap_nostamp["op_id"])
                    assert q_ns is not None
                    while q_ns.get(timeout=5.0) is not None:
                        pass
                    self.assertEqual(len(observed_cmds), 4)

                    # Unreadable stamp file falls back safely to empty string and
                    # rebuilds.
                    observed_cmds.clear()
                    orig_read_text = pathlib.Path.read_text

                    def _flaky_read(self_p: pathlib.Path, *a: Any, **kw: Any) -> str:
                        if self_p.name == ".stepcovnet-stamp":
                            raise OSError("unreadable")
                        return orig_read_text(self_p, *a, **kw)

                    with mock.patch.object(
                        pathlib.Path,
                        "read_text",
                        autospec=True,
                        side_effect=_flaky_read,
                    ):
                        snap_unreadable = mgr.start("cuda")
                        q_ur = mgr.subscribe(snap_unreadable["op_id"])
                        assert q_ur is not None
                        while q_ur.get(timeout=5.0) is not None:
                            pass
                    self.assertEqual(len(observed_cmds), 4)

                # Missing/corrupt manifest fallback stamp when creating overlay,
                # then reusing existing venv.
                root_no_manifest = tmp_p / "data_nomanifest"
                (root_no_manifest / "app").mkdir(parents=True)
                (root_no_manifest / "app" / "requirements-desktop.txt").write_text(
                    "torch\n", encoding="utf-8"
                )
                (root_no_manifest / "app" / "bundle_manifest.json").write_text(
                    "{not json", encoding="utf-8"
                )
                mgr2 = desktop_accel.TorchBackendManager(app_root=root_no_manifest)
                with (
                    mock.patch.object(desktop_accel.sys, "platform", "linux"),
                    mock.patch.object(
                        desktop_accel.subprocess_utils,
                        "run_hidden",
                        side_effect=_fake_uv_steps,
                        autospec=True,
                    ),
                ):
                    snap_nm = mgr2.start("cuda")
                    q_nm = mgr2.subscribe(snap_nm["op_id"])
                    assert q_nm is not None
                    while q_nm.get(timeout=5.0) is not None:
                        pass
                    self.assertEqual(
                        (root_no_manifest / ".venv" / ".stepcovnet-stamp")
                        .read_text(encoding="ascii")
                        .strip(),
                        "overlay_py3.13_auto",
                    )
                    # Second CUDA switch with existing venv and empty manifest
                    # stamp_id reuses venv.
                    observed_cmds.clear()
                    snap_reuse = mgr2.start("cuda")
                    q_re = mgr2.subscribe(snap_reuse["op_id"])
                    assert q_re is not None
                    while q_re.get(timeout=5.0) is not None:
                        pass
                    self.assertEqual(len(observed_cmds), 1)
                self.assertFalse(
                    desktop_accel._write_portable_stamp(root_no_manifest, "", "auto")
                )
                with mock.patch.object(
                    pathlib.Path,
                    "write_text",
                    side_effect=OSError("ro"),
                    autospec=True,
                ):
                    self.assertFalse(
                        desktop_accel._write_portable_stamp(
                            root_no_manifest, "s1", "auto"
                        )
                    )

                # JSON null fields in bundle_manifest.json must fall back cleanly
                # (never stringify to "None"), and Thread.start failure must not wedge mgr.
                root_null = tmp_p / "data_null_manifest"
                (root_null / "app").mkdir(parents=True)
                (root_null / "app" / "requirements-desktop.txt").write_text(
                    "torch\n", encoding="utf-8"
                )
                (root_null / "app" / "bundle_manifest.json").write_text(
                    '{"python_version": null, "wheel_filename": null, "stamp_id": null}\n',
                    encoding="utf-8",
                )
                mgr_null = desktop_accel.TorchBackendManager(app_root=root_null)
                observed_cmds.clear()
                # Thread.start pre-launch failure marks op error (even if log_exception raises)
                # so subsequent retries are never wedged.
                with (
                    mock.patch.object(desktop_accel.sys, "platform", "linux"),
                    mock.patch.object(
                        threading.Thread,
                        "start",
                        side_effect=RuntimeError("thread limit"),
                        autospec=True,
                    ),
                    mock.patch.object(
                        desktop_accel.desktop_logs,
                        "log_exception",
                        side_effect=RuntimeError("log failure"),
                        autospec=True,
                    ),
                    self.assertRaisesRegex(RuntimeError, "thread limit"),
                ):
                    mgr_null.start("cuda")

                # Post-launch BaseException (worker already alive) keeps op "running"
                # so concurrent retry is blocked until active worker finishes.
                uv_entered = threading.Event()
                uv_release = threading.Event()

                def _blocking_uv_steps(
                    cmd: list[str], **_kw: object
                ) -> subprocess.CompletedProcess[str]:
                    uv_entered.set()
                    uv_release.wait(5.0)
                    return _fake_uv_steps(cmd)

                orig_thread_start = threading.Thread.start

                def _interrupt_after_start(self_t: threading.Thread) -> None:
                    orig_thread_start(self_t)
                    uv_entered.wait(5.0)
                    raise KeyboardInterrupt("post-launch interrupt")

                with (
                    mock.patch.object(desktop_accel.sys, "platform", "linux"),
                    mock.patch.object(
                        desktop_accel.subprocess_utils,
                        "run_hidden",
                        side_effect=_blocking_uv_steps,
                        autospec=True,
                    ),
                ):
                    with (
                        mock.patch.object(
                            threading.Thread,
                            "start",
                            side_effect=_interrupt_after_start,
                            autospec=True,
                        ),
                        self.assertRaises(KeyboardInterrupt),
                    ):
                        mgr_null.start("cuda")
                    with self.assertRaisesRegex(ValueError, "already in progress"):
                        mgr_null.start("cpu")
                    uv_release.set()
                    # Wait for the live worker to complete cleanly.
                    active_id = next(iter(reversed(list(mgr_null._ops))))  # noqa: SLF001
                    q_int = mgr_null.subscribe(active_id)
                    assert q_int is not None
                    while q_int.get(timeout=5.0) is not None:
                        pass
                self.assertEqual(observed_cmds[0][1:4], ["python", "install", "3.13"])
                self.assertEqual(
                    (root_null / ".venv" / ".stepcovnet-stamp")
                    .read_text(encoding="ascii")
                    .strip(),
                    "overlay_py3.13_auto",
                )


if __name__ == "__main__":
    unittest.main()
