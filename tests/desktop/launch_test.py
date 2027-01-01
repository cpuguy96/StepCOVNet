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

import torch

from stepcovnet.desktop import launch as desktop_launch
from stepcovnet.generator import presets


def _write_minimal_preset(
    presets_dir: pathlib.Path,
    *,
    name: str = "fast",
    s1_rel: str = "models/release/stage1/run_a/best.pt",
    s1_sha: str = "",
    s2_rel: str = "models/release/stage2/run_b/best.pt",
    s2_sha: str = "",
    kp_rel: str | None = "models/release/stage2a/kp/best.pt",
    kp_sha: str = "",
    s2_extra: tuple[str, str] | None = None,
    meta_rel: str | None = None,
    meta_sha: str = "",
) -> pathlib.Path:
    s2_models = [{"path": s2_rel, "weight": 1.0, "sha256": s2_sha}]
    if s2_extra is not None:
        s2_models.append({"path": s2_extra[0], "weight": 1.0, "sha256": s2_extra[1]})
    decoding: dict[str, object] = {}
    if kp_rel is not None:
        decoding["selection_kind_planner_path"] = kp_rel
    payload = {
        "schema_version": 1,
        "name": name,
        "version": "test-v1",
        "description": "Test desktop preset",
        "stage1": {
            "models": [{"path": s1_rel, "weight": 1.0, "sha256": s1_sha}],
            "threshold": 0.5,
        },
        "stage2": {
            "models": s2_models,
            "blend_mode": "probs",
            "meta_stacker_path": meta_rel,
            "meta_stacker_sha256": meta_sha,
            "kind_planner_sha256": kp_sha,
            "decoding": decoding,
        },
    }
    presets_dir.mkdir(parents=True, exist_ok=True)
    path = presets_dir / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


class AcceleratorDetectionTest(unittest.TestCase):
    def test_detect_accelerator_cuda_and_fallback_name(self) -> None:
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_name",
                return_value="NVIDIA RTX 4090",
                autospec=True,
            ),
            mock.patch.object(
                desktop_launch.runtime,
                "resolve_device",
                return_value=torch.device("cuda"),
                autospec=True,
            ),
        ):
            info = desktop_launch.detect_accelerator()
        self.assertEqual(info.device_type, "cuda")
        self.assertEqual(info.device_name, "NVIDIA RTX 4090")
        self.assertTrue(info.cuda_available)
        self.assertIn(
            "CUDA (NVIDIA RTX 4090)", desktop_launch.format_accelerator_summary(info)
        )

        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_name",
                side_effect=RuntimeError("no ctx"),
                autospec=True,
            ),
            mock.patch.object(
                desktop_launch.runtime,
                "resolve_device",
                return_value=torch.device("cuda"),
                autospec=True,
            ),
        ):
            info_err = desktop_launch.detect_accelerator()
        self.assertEqual(info_err.device_name, "NVIDIA CUDA GPU")

    def test_detect_accelerator_mps_and_cpu(self) -> None:
        fake_mps = mock.Mock(spec=["is_available"])
        fake_mps.is_available.return_value = True
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=False, autospec=True
            ),
            mock.patch.object(torch.backends, "mps", fake_mps),
            mock.patch.object(
                desktop_launch.runtime,
                "resolve_device",
                return_value=torch.device("mps"),
                autospec=True,
            ),
        ):
            info_mps = desktop_launch.detect_accelerator()
        self.assertEqual(info_mps.device_type, "mps")
        self.assertEqual(info_mps.device_name, "Apple Silicon (MPS)")
        self.assertTrue(info_mps.mps_available)

        fake_mps.is_available.return_value = False
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=False, autospec=True
            ),
            mock.patch.object(torch.backends, "mps", fake_mps),
            mock.patch.object(
                desktop_launch.runtime,
                "resolve_device",
                return_value=torch.device("cpu"),
                autospec=True,
            ),
        ):
            info_cpu = desktop_launch.detect_accelerator()
        self.assertEqual(info_cpu.device_type, "cpu")
        self.assertEqual(info_cpu.device_name, "CPU")
        self.assertFalse(info_cpu.cuda_available)


class PortableEnvironmentAndManifestTest(unittest.TestCase):
    def test_configure_portable_environment_sets_and_respects_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "portable"
            portable_presets = root / "app" / "configs" / "generation"
            portable_presets.mkdir(parents=True)
            with mock.patch.dict(os.environ, {"HF_HOME": "/existing/hf"}, clear=True):
                applied = desktop_launch.configure_portable_environment(root)
                self.assertEqual(applied[presets.APP_ROOT_ENV_VAR], str(root.resolve()))
                self.assertEqual(
                    applied[presets.PRESETS_ENV_VAR], str(portable_presets.resolve())
                )
                self.assertEqual(applied["HF_HOME"], "/existing/hf")
                self.assertEqual(applied["HF_HUB_DISABLE_SYMLINKS_WARNING"], "1")
                self.assertEqual(applied["STEPCOVNET_BEAT_MERT_CACHE_MAX_GIB"], "1.0")
                self.assertEqual(applied["STEPCOVNET_AUX_CACHE_MAX_GIB"], "1.0")
                self.assertTrue((root / "cache").is_dir())
                self.assertTrue((root / "models").is_dir())

                overwritten = desktop_launch.configure_portable_environment(
                    root, overwrite=True
                )
                self.assertEqual(
                    overwritten["HF_HOME"], str((root / "cache" / "hf_cache").resolve())
                )
                self.assertEqual(
                    overwritten["STEPCOVNET_BEAT_MERT_CACHE_MAX_GIB"], "1.0"
                )

    def test_configure_portable_environment_fallback_presets_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "repo_layout"
            with mock.patch.dict(os.environ, {}, clear=True):
                applied = desktop_launch.configure_portable_environment(root)
            self.assertEqual(
                applied[presets.PRESETS_ENV_VAR],
                str((root / "configs" / "generation").resolve()),
            )

    def test_load_bundle_manifest_and_resolve_weights_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            self.assertEqual(desktop_launch.load_bundle_manifest(root), {})
            manifest_path = root / desktop_launch.BUNDLE_MANIFEST_REL
            manifest_path.parent.mkdir(parents=True)
            manifest_path.write_text("{bad json", encoding="utf-8")
            self.assertEqual(desktop_launch.load_bundle_manifest(root), {})
            manifest_path.write_text('["not-a-dict"]', encoding="utf-8")
            self.assertEqual(desktop_launch.load_bundle_manifest(root), {})

            manifest_path.write_text(
                json.dumps({"weights_base_url": "https://mirror.example/models"}),
                encoding="utf-8",
            )
            self.assertEqual(
                desktop_launch.load_bundle_manifest(root)["weights_base_url"],
                "https://mirror.example/models",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(
                    desktop_launch.resolve_weights_base_url(None, app_root=root),
                    "https://mirror.example/models",
                )
                self.assertEqual(
                    desktop_launch.resolve_weights_base_url(None, app_root=None),
                    desktop_launch.DEFAULT_WEIGHTS_BASE_URL,
                )
                self.assertIsNone(
                    desktop_launch.resolve_weights_base_url(
                        None, app_root=None, use_default=False
                    )
                )
                self.assertIsNone(
                    desktop_launch.resolve_weights_base_url("off", app_root=root)
                )
                self.assertEqual(
                    desktop_launch.resolve_weights_base_url(
                        "https://cli.example", app_root=root
                    ),
                    "https://cli.example",
                )
            with mock.patch.dict(
                os.environ,
                {desktop_launch.WEIGHTS_BASE_URL_ENV_VAR: "https://env.example"},
                clear=True,
            ):
                self.assertEqual(
                    desktop_launch.resolve_weights_base_url(None, app_root=root),
                    "https://env.example",
                )
            with mock.patch.dict(
                os.environ,
                {desktop_launch.WEIGHTS_BASE_URL_ENV_VAR: "off"},
                clear=True,
            ):
                self.assertIsNone(
                    desktop_launch.resolve_weights_base_url(None, app_root=root)
                )

            manifest_path.write_text(
                json.dumps({"weights_base_url": "off"}),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertIsNone(
                    desktop_launch.resolve_weights_base_url(None, app_root=root)
                )

            # Plaintext http:// in bundle_manifest.json is rejected.
            manifest_path.write_text(
                json.dumps({"weights_base_url": "http://insecure.example/models"}),
                encoding="utf-8",
            )
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                self.assertRaisesRegex(ValueError, "Unsupported download URL scheme"),
            ):
                desktop_launch.resolve_weights_base_url(None, app_root=root)


class UrlValidationAndRedirectSecurityTest(unittest.TestCase):
    def test_validate_download_url_blocks_smb_file_hosts_and_bad_schemes(self) -> None:
        self.assertEqual(
            desktop_launch.validate_download_url("file:///tmp/model.pt"),
            "file:///tmp/model.pt",
        )
        self.assertEqual(
            desktop_launch.validate_download_url("file://localhost/tmp/model.pt"),
            "file://localhost/tmp/model.pt",
        )
        with self.assertRaisesRegex(ValueError, "Remote file:// URL host"):
            desktop_launch.validate_download_url("file://evil-smb/share/model.pt")
        with self.assertRaisesRegex(ValueError, "Unsupported download URL scheme"):
            desktop_launch.validate_download_url("ftp://bad.example/model.pt")
        with self.assertRaisesRegex(ValueError, "missing host"):
            desktop_launch.validate_download_url("https:///nohost")

    def test_redirect_handler_blocks_https_downgrade_and_bad_scheme(self) -> None:
        handler = desktop_launch._ValidatedRedirectHandler(
            frozenset({"https", "http", "file"})
        )
        req = urllib.request.Request("https://cdn.example.com/model.pt")
        with self.assertRaisesRegex(ValueError, "Unsupported download URL scheme"):
            handler.redirect_request(
                req, None, 302, "Found", {}, "http://downgraded.example.com/model.pt"
            )
        with self.assertRaisesRegex(ValueError, "Unsupported download URL scheme"):
            handler.redirect_request(
                req, None, 302, "Found", {}, "ftp://evil.example.com/model.pt"
            )
        redirected = handler.redirect_request(
            req, None, 302, "Found", {}, "https://mirror.example.com/model.pt"
        )
        self.assertIsNotNone(redirected)

    def test_remote_http_download_requires_pinned_sha256_by_default(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "without pinned SHA-256"),
        ):
            desktop_launch.download_file_verified(
                "https://cdn.example.com/model.pt",
                pathlib.Path(tmp) / "model.pt",
                expected_sha256="",
            )


class PresetDownloadAndSyncTest(unittest.TestCase):
    def test_collect_preset_download_items_dedup_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pdir = root / "app" / "configs" / "generation"
            _write_minimal_preset(
                pdir,
                s1_rel="models/s1.pt",
                s1_sha="aa" * 32,
                s2_rel="models/s2a.pt",
                s2_sha="bb" * 32,
                s2_extra=("models/s2a.pt", ""),
                kp_rel="models/kp.pt",
                kp_sha="cc" * 32,
                meta_rel="models/meta.pt",
                meta_sha="dd" * 32,
            )
            items = desktop_launch.collect_preset_download_items(
                "fast",
                base_url="https://cdn.example.com/weights/",
                app_root=root,
                presets_dir=pdir,
            )
            self.assertEqual(
                [i.rel_path for i in items],
                ["models/s1.pt", "models/s2a.pt", "models/meta.pt", "models/kp.pt"],
            )
            self.assertEqual(
                items[0].url, "https://cdn.example.com/weights/models/s1.pt"
            )

            # GitHub Releases base URL maps nested paths to flat '--' asset filenames.
            self.assertTrue(
                desktop_launch.is_github_releases_base_url(
                    desktop_launch.DEFAULT_WEIGHTS_BASE_URL
                )
            )
            self.assertFalse(
                desktop_launch.is_github_releases_base_url("https://cdn.example.com/w")
            )
            self.assertEqual(
                desktop_launch.github_release_asset_name("models/release/s1/best.pt"),
                "models--release--s1--best.pt",
            )
            gh_items = desktop_launch.collect_preset_download_items(
                "fast",
                base_url=desktop_launch.DEFAULT_WEIGHTS_BASE_URL,
                app_root=root,
                presets_dir=pdir,
            )
            self.assertEqual(
                gh_items[0].url,
                f"{desktop_launch.DEFAULT_WEIGHTS_BASE_URL}/models--s1.pt",
            )

            for bad_name, bad_rel, match in (
                ("bad_traverse", "../escape.pt", "escape"),
                ("bad_dot", ".", "escape"),
                ("bad_nul", "models/a\x00b.pt", "NUL"),
                ("bad_abs", "/abs/model.pt", "relative"),
            ):
                _write_minimal_preset(pdir, name=bad_name, s1_rel=bad_rel)
                with self.assertRaisesRegex(ValueError, match):
                    desktop_launch.collect_preset_download_items(
                        bad_name,
                        base_url="https://cdn.example.com",
                        app_root=root,
                        presets_dir=pdir,
                    )

            with self.assertRaisesRegex(ValueError, "empty"):
                desktop_launch._normalize_rel_checkpoint_path("   ")

            _write_minimal_preset(
                pdir,
                name="bad_conflict",
                s1_rel="models/dup.pt",
                s1_sha="11" * 32,
                s2_rel="models/dup.pt",
                s2_sha="22" * 32,
            )
            with self.assertRaisesRegex(ValueError, "Conflicting SHA-256"):
                desktop_launch.collect_preset_download_items(
                    "bad_conflict",
                    base_url="https://cdn.example.com",
                    app_root=root,
                    presets_dir=pdir,
                )

    def test_ensure_preset_weights_blocks_traversal_even_when_target_exists(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            outside = tmp_p / "outside.pt"
            outside.write_bytes(b"secret")
            app_root = tmp_p / "portable_app"
            pdir = app_root / "app" / "configs" / "generation"
            _write_minimal_preset(
                pdir, name="evil", s1_rel="../outside.pt", kp_rel=None
            )
            with self.assertRaisesRegex(ValueError, "escape"):
                desktop_launch.ensure_preset_weights(
                    "evil", app_root=app_root, presets_dir=pdir
                )

            # Symlink inside app_root escaping outside app_root is also blocked.
            outside_dir = tmp_p / "outside_models"
            outside_dir.mkdir()
            sym_app = tmp_p / "sym_app"
            sym_pdir = sym_app / "app" / "configs" / "generation"
            _write_minimal_preset(
                sym_pdir, name="sym_escape", s1_rel="models/s1.pt", kp_rel=None
            )
            (sym_app / "models").symlink_to(outside_dir, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "escapes app root"):
                desktop_launch.collect_preset_download_items(
                    "sym_escape",
                    base_url="https://cdn.example.com",
                    app_root=sym_app,
                    presets_dir=sym_pdir,
                )
            with self.assertRaisesRegex(ValueError, "escapes app root"):
                desktop_launch.ensure_preset_weights(
                    "sym_escape", app_root=sym_app, presets_dir=sym_pdir
                )

    def test_download_file_verified_and_ensure_preset_weights_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            mirror_root = tmp_p / "mirror"
            app_root = tmp_p / "portable_app"
            pdir = app_root / "app" / "configs" / "generation"

            files = {
                "models/release/stage1/r1/best.pt": b"stage1-bytes",
                "models/release/stage2/r2/best.pt": b"stage2-bytes",
                "models/release/stage2/r3/best.pt": b"stage2b-bytes",
                "models/release/meta/ms.pt": b"meta-bytes",
                "models/release/stage2a/kp/best.pt": b"kp-bytes",
            }
            digests: dict[str, str] = {}
            for rel, data in files.items():
                src = mirror_root / rel
                src.parent.mkdir(parents=True, exist_ok=True)
                src.write_bytes(data)
                digests[rel] = hashlib.sha256(data).hexdigest()

            _write_minimal_preset(
                pdir,
                s1_rel="models/release/stage1/r1/best.pt",
                s1_sha=digests["models/release/stage1/r1/best.pt"],
                s2_rel="models/release/stage2/r2/best.pt",
                s2_sha=digests["models/release/stage2/r2/best.pt"],
                s2_extra=(
                    "models/release/stage2/r3/best.pt",
                    digests["models/release/stage2/r3/best.pt"],
                ),
                meta_rel="models/release/meta/ms.pt",
                meta_sha=digests["models/release/meta/ms.pt"],
                kp_rel="models/release/stage2a/kp/best.pt",
                kp_sha=digests["models/release/stage2a/kp/best.pt"],
            )

            with (
                mock.patch.dict(
                    os.environ,
                    {desktop_launch.WEIGHTS_BASE_URL_ENV_VAR: "off"},
                    clear=True,
                ),
                self.assertRaises(FileNotFoundError),
            ):
                desktop_launch.ensure_preset_weights(
                    "fast", app_root=app_root, presets_dir=pdir
                )

            seen_progress: list[tuple[str, int, int | None]] = []
            downloaded = desktop_launch.ensure_preset_weights(
                "fast",
                app_root=app_root,
                base_url=mirror_root.as_uri(),
                presets_dir=pdir,
                progress_cb=lambda rel, done, total: seen_progress.append(
                    (rel, done, total)
                ),
            )
            self.assertEqual(len(downloaded), 5)
            self.assertEqual(len(seen_progress), 5)
            for rel, data in files.items():
                self.assertEqual((app_root / rel).read_bytes(), data)

            # Second call reuses existing verified local files (including meta + kp).
            reused = desktop_launch.ensure_preset_weights(
                "fast", app_root=app_root, presets_dir=pdir
            )
            self.assertEqual(len(reused), 5)

            # Download into fresh root with progress_cb=None also succeeds.
            fresh_root = tmp_p / "fresh_portable_app"
            downloaded_no_cb = desktop_launch.ensure_preset_weights(
                "fast",
                app_root=fresh_root,
                base_url=mirror_root.as_uri(),
                presets_dir=pdir,
                progress_cb=None,
            )
            self.assertEqual(len(downloaded_no_cb), 5)

            # Bad expected hash rejects download and leaves no .part file.
            dest_bad = app_root / "models" / "bad.pt"
            src_one = (mirror_root / "models/release/stage1/r1/best.pt").as_uri()
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                desktop_launch.download_file_verified(
                    src_one, dest_bad, expected_sha256="00" * 32
                )
            self.assertFalse(dest_bad.exists())
            self.assertEqual(list(dest_bad.parent.glob("*.part")), [])

            # Existing valid file returns False (skipped).
            self.assertFalse(
                desktop_launch.download_file_verified(
                    src_one,
                    app_root / "models/release/stage1/r1/best.pt",
                    expected_sha256=digests["models/release/stage1/r1/best.pt"],
                )
            )

    def test_download_file_verified_and_ensure_preset_weights_cancel_mid_stream(
        self,
    ) -> None:
        arrived = threading.Event()
        release = threading.Event()
        payload = b"z" * 131072
        expected_sha = hashlib.sha256(payload).hexdigest()

        class _StallOnceHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                arrived.set()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                try:
                    self.wfile.write(payload[:1024])
                    self.wfile.flush()
                    release.wait(timeout=10.0)
                except OSError:
                    return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StallOnceHandler)
        port = srv.server_address[1]
        threading.Thread(
            target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = pathlib.Path(tmp)
                app_root = tmp_p / "app"
                pdir = app_root / "app" / "configs" / "generation"
                _write_minimal_preset(
                    pdir,
                    s1_rel="models/s1.pt",
                    s1_sha=expected_sha,
                    s2_rel="models/s2.pt",
                    s2_sha=expected_sha,
                    kp_rel=None,
                )

                # Pre-cancelled event aborts before any network call.
                pre_cancel = threading.Event()
                pre_cancel.set()
                with self.assertRaises(desktop_launch.DownloadCancelledError):
                    desktop_launch.download_file_verified(
                        f"http://127.0.0.1:{port}/models/s1.pt",
                        app_root / "models/s1.pt",
                        expected_sha256=expected_sha,
                        cancel_event=pre_cancel,
                    )
                with self.assertRaises(desktop_launch.DownloadCancelledError):
                    desktop_launch.ensure_preset_weights(
                        "fast",
                        app_root=app_root,
                        base_url=f"http://127.0.0.1:{port}",
                        presets_dir=pdir,
                        cancel_event=pre_cancel,
                    )

                # Mid-stream cancel aborts stalled HTTP socket promptly and cleans .part.
                mid_cancel = threading.Event()

                def _cancel_when_stalled() -> None:
                    if arrived.wait(timeout=3.0):
                        time.sleep(0.08)
                        mid_cancel.set()

                t_cancel = threading.Thread(target=_cancel_when_stalled, daemon=True)
                t_cancel.start()
                t0 = time.monotonic()
                with self.assertRaises(desktop_launch.DownloadCancelledError):
                    desktop_launch.ensure_preset_weights(
                        "fast",
                        app_root=app_root,
                        base_url=f"http://127.0.0.1:{port}",
                        presets_dir=pdir,
                        cancel_event=mid_cancel,
                    )
                t_cancel.join(timeout=2.0)
                self.assertLess(time.monotonic() - t0, 2.0)
                self.assertFalse((app_root / "models/s1.pt").exists())
                self.assertEqual(list((app_root / "models").glob("*.part")), [])
        finally:
            release.set()
            srv.shutdown()
            srv.server_close()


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
            _write_minimal_preset(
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

            # --no-gui with sys.stdout=None (pythonw.exe) exits cleanly without printing.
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
            _write_minimal_preset(pdir, kp_rel=None)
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
            _write_minimal_preset(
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
            _write_minimal_preset(pdir, kp_rel=None)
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

            # Fresh subprocess verifies desktop startup + fast bootstrap never load heavy ML libs.
            probe_code = (
                "import json, sys; "
                "import stepcovnet.desktop.launch, stepcovnet.desktop.ui_app; "
                "from stepcovnet.desktop import state as ds; "
                f"st = ds.DesktopState(app_root={str(app_root)!r}, cache_dir={str(app_root / 'cache')!r}); "
                "bp = st.bootstrap_payload(token='tok'); "
                "heavy = [m for m in ('torch','numpy','scipy','librosa','fla','transformers','gdown','soundfile') if m in sys.modules]; "
                "print(json.dumps({'heavy': heavy, 'probing': bp['models']['hardware']['probing']}))"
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

        # Thin Online-only install without torch falls back to Online accelerator info cleanly.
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
