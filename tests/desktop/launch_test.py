from __future__ import annotations

import hashlib
import http.server
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from unittest import mock

from stepcovnet.desktop import launch as desktop_launch
from stepcovnet.generator import presets
from tests.desktop import _launch_test_helpers as _h


class DesktopLaunchMainCliTest(unittest.TestCase):
    def test_main_check_download_windowed_error_and_gui_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            mirror_root = tmp_p / "mirror"
            app_root = tmp_p / "app_root"
            pdir = app_root / "app" / "configs" / "generation"

            # Multi-chunk file (> 1 MiB) exercises both intermediate and final progress.
            s1_bytes = b"x" * (1024 * 1024 + 16)
            s2_bytes = b"s2"
            (mirror_root / "models/s1.pt").parent.mkdir(parents=True, exist_ok=True)
            (mirror_root / "models/s1.pt").write_bytes(s1_bytes)
            (mirror_root / "models/s2.pt").write_bytes(s2_bytes)
            _h._write_minimal_preset(
                pdir,
                s1_rel="models/s1.pt",
                s1_sha=hashlib.sha256(s1_bytes).hexdigest(),
                s2_rel="models/s2.pt",
                s2_sha=hashlib.sha256(s2_bytes).hexdigest(),
                kp_rel=None,
            )

            # Env-resolved app_root works with --check.
            stdout = io.StringIO()
            with (
                mock.patch.dict(
                    os.environ, {presets.APP_ROOT_ENV_VAR: str(app_root)}, clear=True
                ),
                mock.patch("sys.stdout", stdout),
            ):
                rc = desktop_launch.main(["--check"])
            self.assertEqual(rc, 0)
            out_txt = stdout.getvalue()
            self.assertIn("Compute device:", out_txt)
            self.assertIn("Target preset: fast (checkpoints ready: False)", out_txt)

            # Sync via --download-preset --no-gui using real file:// mirror.
            stdout2 = io.StringIO()
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch("sys.stdout", stdout2),
            ):
                rc2 = desktop_launch.main(
                    [
                        "--app-root",
                        str(app_root),
                        "--download-preset",
                        "--weights-base-url",
                        mirror_root.as_uri(),
                        "--no-gui",
                    ]
                )
            self.assertEqual(rc2, 0)
            self.assertTrue((app_root / "models/s1.pt").is_file())
            self.assertIn("[verified] models/s1.pt", stdout2.getvalue())

            # Bad manifest weights_base_url (http://) exits 1 and logs error.
            bad_root = tmp_p / "bad_manifest_root"
            bad_manifest = bad_root / desktop_launch.BUNDLE_MANIFEST_REL
            bad_manifest.parent.mkdir(parents=True)
            bad_manifest.write_text(
                json.dumps({"weights_base_url": "http://bad.example/w"}),
                encoding="utf-8",
            )
            fake_mb = mock.Mock(spec=["showerror"])
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch("sys.stderr", None),
                mock.patch.object(
                    desktop_launch.importlib,
                    "import_module",
                    return_value=fake_mb,
                    autospec=True,
                ),
            ):
                rc_bad_url = desktop_launch.main(["--app-root", str(bad_root)])
            self.assertEqual(rc_bad_url, 1)
            fake_mb.showerror.assert_called_once()
            self.assertTrue((bad_root / "cache" / "desktop_launch.log").is_file())

            # Missing preset URL with --download-preset exits 1 cleanly.
            stderr = io.StringIO()
            with (
                mock.patch.dict(
                    os.environ,
                    {desktop_launch.WEIGHTS_BASE_URL_ENV_VAR: "off"},
                    clear=True,
                ),
                mock.patch("sys.stderr", stderr),
            ):
                rc_err = desktop_launch.main(
                    [
                        "--app-root",
                        str(tmp_p / "empty_root"),
                        "--preset",
                        "fast",
                        "--download-preset",
                    ]
                )
            self.assertEqual(rc_err, 1)
            self.assertIn("Weight sync failed", stderr.getvalue())

            # --check without --app-root / env still succeeds and omits Portable root.
            stdout_no_root = io.StringIO()
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch("sys.stdout", stdout_no_root),
            ):
                rc_no_root = desktop_launch.main(["--check"])
            self.assertEqual(rc_no_root, 0)
            self.assertNotIn("Portable root:", stdout_no_root.getvalue())

            # --no-gui with sys.stdout=None (pythonw.exe) exits cleanly without output.
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch("sys.stdout", None),
            ):
                rc_silent = desktop_launch.main(
                    ["--app-root", str(app_root), "--no-gui"]
                )
            self.assertEqual(rc_silent, 0)

            # Headless error with no app_root and sys.stderr=None exits 1 silently.
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch("sys.stderr", None),
            ):
                rc_headless_err = desktop_launch.main(
                    ["--weights-base-url", "ftp://bad.example/w", "--no-gui"]
                )
            self.assertEqual(rc_headless_err, 1)

            # Default mode delegates to launch_gui() (which lazily imports ui_app).
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(
                    desktop_launch, "launch_gui", return_value=0, autospec=True
                ) as mock_gui,
            ):
                rc_gui = desktop_launch.main(["--app-root", str(app_root)])
            self.assertEqual(rc_gui, 0)
            mock_gui.assert_called_once_with()

            fake_ui_mod = mock.Mock(spec=["main"])
            fake_ui_mod.main.return_value = 0
            with mock.patch.object(
                desktop_launch.importlib,
                "import_module",
                return_value=fake_ui_mod,
                autospec=True,
            ):
                self.assertEqual(desktop_launch.launch_gui(), 0)

    def test_python_m_entrypoint_executes_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_root = pathlib.Path(tmp) / "portable"
            pdir = app_root / "app" / "configs" / "generation"
            _h._write_minimal_preset(pdir, kp_rel=None)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            res = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "stepcovnet.desktop.launch",
                    "--app-root",
                    str(app_root),
                    "--check",
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"stderr: {res.stderr}")
            self.assertIn("Compute device:", res.stdout)
            self.assertIn("Target preset: fast (checkpoints ready: False)", res.stdout)

    def test_download_and_ensure_preset_cancellation_paths(self) -> None:
        # 1. Pre-header HTTP stall aborts via socket shutdown -> DownloadCancelledError.
        arrived = threading.Event()
        release = threading.Event()

        class _PreHeaderStallHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                arrived.set()
                release.wait(timeout=10.0)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _PreHeaderStallHandler)
        base_url = f"http://127.0.0.1:{srv.server_address[1]}"
        threading.Thread(
            target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        cancel_ev = threading.Event()

        def _cancel_on_arrival() -> None:
            if arrived.wait(timeout=3.0):
                time.sleep(0.05)
                cancel_ev.set()

        t_c = threading.Thread(target=_cancel_on_arrival, daemon=True)
        t_c.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = pathlib.Path(tmp)
                with self.assertRaises(desktop_launch.DownloadCancelledError):
                    desktop_launch.download_file_verified(
                        f"{base_url}/weights.pt",
                        tmp_p / "weights.pt",
                        allow_unverified_remote=True,
                        timeout_sec=5.0,
                        cancel_event=cancel_ev,
                    )
        finally:
            release.set()
            t_c.join(timeout=2.0)
            srv.shutdown()
            srv.server_close()

        # 2. Mid-transfer progress_cb cancel + ensure_preset_weights multi-file cancel.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            mirror_root = tmp_p / "mirror"
            app_root = tmp_p / "portable"
            pdir = app_root / "app" / "configs" / "generation"
            s1_bytes = b"a" * (128 * 1024)
            s2_bytes = b"b" * (128 * 1024)
            (mirror_root / "models").mkdir(parents=True)
            (mirror_root / "models" / "s1.pt").write_bytes(s1_bytes)
            (mirror_root / "models" / "s2.pt").write_bytes(s2_bytes)
            _h._write_minimal_preset(
                pdir,
                s1_rel="models/s1.pt",
                s1_sha=hashlib.sha256(s1_bytes).hexdigest(),
                s2_rel="models/s2.pt",
                s2_sha=hashlib.sha256(s2_bytes).hexdigest(),
                kp_rel=None,
            )

            ev_chunk = threading.Event()

            def _cancel_on_chunk(_done: int, _total: int | None) -> None:
                ev_chunk.set()

            with self.assertRaises(desktop_launch.DownloadCancelledError):
                desktop_launch.download_file_verified(
                    (mirror_root / "models" / "s1.pt").as_uri(),
                    app_root / "models" / "s1.pt",
                    expected_sha256=hashlib.sha256(s1_bytes).hexdigest(),
                    progress_cb=_cancel_on_chunk,
                    cancel_event=ev_chunk,
                )

            # Cancel between file 1 and file 2 in ensure_preset_weights.
            ev_between = threading.Event()

            def _cancel_after_first(rel: str, done: int, total: int | None) -> None:
                if rel == "models/s1.pt" and total is not None and done >= total:
                    ev_between.set()

            with self.assertRaises(desktop_launch.DownloadCancelledError):
                desktop_launch.ensure_preset_weights(
                    "fast",
                    app_root=app_root,
                    base_url=mirror_root.as_uri(),
                    presets_dir=pdir,
                    progress_cb=_cancel_after_first,
                    cancel_event=ev_between,
                )

            # Cancel during pre-existing file verification loop.
            (app_root / "models").mkdir(parents=True, exist_ok=True)
            (app_root / "models" / "s1.pt").write_bytes(s1_bytes)
            (app_root / "models" / "s2.pt").write_bytes(s2_bytes)
            ev_verify = threading.Event()
            orig_verify = desktop_launch.preset_loading.verify_file_sha256

            def _verify_and_cancel(path: pathlib.Path, sha: str) -> None:
                orig_verify(path, sha)
                ev_verify.set()

            with (
                mock.patch.object(
                    desktop_launch.preset_loading,
                    "verify_file_sha256",
                    side_effect=_verify_and_cancel,
                    autospec=True,
                ),
                self.assertRaises(desktop_launch.DownloadCancelledError),
            ):
                desktop_launch.ensure_preset_weights(
                    "fast",
                    app_root=app_root,
                    presets_dir=pdir,
                    cancel_event=ev_verify,
                )

        # 3. Redirect handler blocks http -> file:// redirect escalation.
        redir_handler = desktop_launch._ValidatedRedirectHandler(  # noqa: SLF001
            desktop_launch._ALLOWED_REDIRECT_SCHEMES  # noqa: SLF001
        )
        with self.assertRaises(ValueError):
            redir_handler.redirect_request(
                urllib.request.Request("http://127.0.0.1/weights.pt"),
                None,
                302,
                "Found",
                {},
                "file:///etc/passwd",
            )

    def test_gui_launch_skips_accelerator_probe_and_avoids_heavy_ml_imports(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app_root = pathlib.Path(tmp) / "portable"
            pdir = app_root / "app" / "configs" / "generation"
            _h._write_minimal_preset(pdir, kp_rel=None)
            # GUI launch must not invoke detect_accelerator (avoids torch/CUDA init).
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(
                    desktop_launch,
                    "detect_accelerator",
                    side_effect=AssertionError("detect_accelerator called in GUI mode"),
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_launch, "launch_gui", return_value=0, autospec=True
                ) as mock_gui,
            ):
                self.assertEqual(desktop_launch.main(["--app-root", str(app_root)]), 0)
            mock_gui.assert_called_once_with()

            # Fresh subprocess checks startup + fast bootstrap never load heavy ML libs.
            probe_code = (
                "import json, sys; "
                "import stepcovnet.desktop.launch, stepcovnet.desktop.ui_app; "
                "from stepcovnet.desktop import state as ds; "
                f"st = ds.DesktopState(app_root={str(app_root)!r}, "
                f"cache_dir={str(app_root / 'cache')!r}); "
                "bp = st.bootstrap_payload(token='tok'); "
                "ml = ('torch','numpy','scipy','librosa',"
                "'fla','transformers','gdown','soundfile'); "
                "heavy = [m for m in ml if m in sys.modules]; "
                "probing = bp['models']['hardware']['probing']; "
                "print(json.dumps({'heavy': heavy, 'probing': probing}))"
            )
            res = subprocess.run(
                [sys.executable, "-c", probe_code],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"stderr: {res.stderr}")
            out = json.loads(res.stdout)
            self.assertEqual(out["heavy"], [])
            self.assertTrue(out["probing"])

        self.assertIsNotNone(desktop_launch.__getattr__("runtime"))
        with self.assertRaises(AttributeError):
            _ = desktop_launch.__getattr__("does_not_exist")

        # Thin Online-only install without torch falls back cleanly.
        orig_import = desktop_launch.importlib.import_module
        saved_torch = desktop_launch.__dict__.pop("torch", None)
        try:
            with mock.patch.object(
                desktop_launch.importlib,
                "import_module",
                side_effect=lambda name, *a, **kw: (
                    (_ for _ in ()).throw(
                        ModuleNotFoundError("No module named 'torch'")
                    )
                    if name == "torch"
                    else orig_import(name, *a, **kw)
                ),
                autospec=True,
            ):
                online_info = desktop_launch.detect_accelerator()
            self.assertEqual(online_info.device_type, "online")
            self.assertEqual(online_info.device_name, "Online only")
            self.assertEqual(online_info.torch_version, "")
        finally:
            if saved_torch is not None:
                desktop_launch.__dict__["torch"] = saved_torch

    def test_null_manifest_fields_whitespace_preset_and_oserror_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "portable"
            pdir = root / "app" / "configs" / "generation"
            _h._write_minimal_preset(pdir, kp_rel=None)
            manifest = root / desktop_launch.BUNDLE_MANIFEST_REL
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(
                json.dumps({"weights_base_url": None, "default_preset": None}),
                encoding="utf-8",
            )
            # JSON null values must fall back to defaults instead of stringifying to "None".
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(
                    desktop_launch.resolve_weights_base_url(app_root=root),
                    desktop_launch.DEFAULT_WEIGHTS_BASE_URL,
                )
            stdout = io.StringIO()
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch("sys.stdout", stdout),
            ):
                rc = desktop_launch.main(
                    ["--app-root", str(root), "--preset", "   ", "--check"]
                )
            self.assertEqual(rc, 0)
            self.assertIn("Target preset: fast", stdout.getvalue())

            # ENAMETOOLONG / is_file() OSError returns {} cleanly on Py3.12-3.14.
            self.assertEqual(
                desktop_launch.load_bundle_manifest(pathlib.Path(tmp) / ("z" * 300)),
                {},
            )
            with mock.patch.object(
                pathlib.Path,
                "is_file",
                side_effect=OSError("permission denied"),
                autospec=True,
            ):
                self.assertEqual(desktop_launch.load_bundle_manifest(root), {})
