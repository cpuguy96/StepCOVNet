from __future__ import annotations

import http.server
import importlib.metadata
import json
import os
import pathlib
import tempfile
import threading
import unittest
from unittest import mock

from stepcovnet.desktop import updates as desktop_updates


class AppUpdateCheckTest(unittest.TestCase):
    def test_semver_comparison_channel_and_url_allowlist(self) -> None:
        self.assertTrue(desktop_updates.is_newer_version("2.1.2", "2.1.1"))
        self.assertTrue(desktop_updates.is_newer_version("v2.2.0", "2.1.9"))
        self.assertTrue(desktop_updates.is_newer_version("2.1.2", "2.1.2-rc1"))
        self.assertFalse(desktop_updates.is_newer_version("2.1.1", "2.1.1"))
        self.assertFalse(desktop_updates.is_newer_version("2.1.2-rc1", "2.1.2"))
        self.assertFalse(desktop_updates.is_newer_version("not-a-ver", "2.1.1"))

        with mock.patch.dict(os.environ, {"STEPCOVNET_MSIX": "1"}, clear=False):
            self.assertEqual(desktop_updates.detect_install_channel(), "msix")
        with mock.patch.dict(
            os.environ,
            {
                "STEPCOVNET_MSIX": "0",
                "STEPCOVNET_BUNDLE_ROOT": r"C:\Program Files\WindowsApps\App_1.0",
            },
            clear=False,
        ):
            self.assertEqual(desktop_updates.detect_install_channel(), "msix")
        with mock.patch.dict(
            os.environ,
            {"STEPCOVNET_MSIX": "", "STEPCOVNET_BUNDLE_ROOT": ""},
            clear=False,
        ):
            self.assertEqual(desktop_updates.detect_install_channel(), "direct")

        self.assertEqual(
            desktop_updates.validate_external_update_url(
                "https://stepcov.net/download"
            ),
            "https://stepcov.net/download",
        )
        self.assertEqual(
            desktop_updates.validate_external_update_url(
                desktop_updates.DEFAULT_MS_STORE_URL
            ),
            desktop_updates.DEFAULT_MS_STORE_URL,
        )
        for bad_url in (
            "http://stepcov.net/download",
            "https://evil.example/download",
            "https://stepcov.net/foo%5cbar",
            "https://github.com/cpuguy96/StepCOVNet/../../other/repo",
            "https://github.com/cpuguy96/StepCOVNet/%2e%2e/%2e%2e/other/repo",
            "https://apps.microsoft.com/detail/9PM43QZT7GFHextra",
            "https://apps.microsoft.com/detail/9PM43QZT7GFH;x=1",
            "https://github.com/cpuguy96/StepCOVNet;x=1",
            "https://stepcov.net:/download",
            "https://stepcov.net/download\nX-Injected: 1",
            "https://stepcov.net/download\x7f",
            "",
            "javascript:alert(1)",
            "file:///etc/passwd",
        ):
            with self.assertRaises(ValueError):
                desktop_updates.validate_external_update_url(bad_url)

        with mock.patch.object(
            desktop_updates.webbrowser,
            "open",
            side_effect=OSError("no browser"),
            autospec=True,
        ):
            self.assertFalse(
                desktop_updates.open_external_update_url("https://stepcov.net/download")
            )

        # Installed version falls back from None / missing / blank / corrupt manifest
        # to package metadata and finally "0.0.0".
        with tempfile.TemporaryDirectory() as tmp:
            bad_root = pathlib.Path(tmp) / "bad_ver"
            (bad_root / "app").mkdir(parents=True)
            with mock.patch.object(
                desktop_updates.importlib.metadata,
                "version",
                return_value="2.9.9",
                autospec=True,
            ):
                self.assertEqual(desktop_updates.get_installed_version(None), "2.9.9")
                self.assertEqual(
                    desktop_updates.get_installed_version(bad_root), "2.9.9"
                )
                (bad_root / "app" / "bundle_manifest.json").write_text(
                    '{"version":""}', encoding="utf-8"
                )
                self.assertEqual(
                    desktop_updates.get_installed_version(bad_root), "2.9.9"
                )
                (bad_root / "app" / "bundle_manifest.json").write_text(
                    "{corrupt", encoding="utf-8"
                )
                self.assertEqual(
                    desktop_updates.get_installed_version(bad_root), "2.9.9"
                )
                (bad_root / "app" / "bundle_manifest.json").write_text(
                    '["not-a-dict"]', encoding="utf-8"
                )
                self.assertEqual(
                    desktop_updates.get_installed_version(bad_root), "2.9.9"
                )
                (bad_root / "app" / "bundle_manifest.json").write_text(
                    '{"version":123}', encoding="utf-8"
                )
                self.assertEqual(
                    desktop_updates.get_installed_version(bad_root), "2.9.9"
                )
                # Source checkout pyproject.toml takes precedence over stale
                # venv metadata while blank, non-string, non-table, or corrupt
                # pyproject.toml falls back cleanly.
                (bad_root / "pyproject.toml").write_text(
                    '[project]\nversion = "2.1.1"\n', encoding="utf-8"
                )
                self.assertEqual(
                    desktop_updates.get_installed_version(bad_root), "2.1.1"
                )
                # Explicit bundle_manifest.json always takes precedence over
                # pyproject.toml.
                (bad_root / "app" / "bundle_manifest.json").write_text(
                    '{"version":"3.4.5"}', encoding="utf-8"
                )
                self.assertEqual(
                    desktop_updates.get_installed_version(bad_root), "3.4.5"
                )
                (bad_root / "app" / "bundle_manifest.json").unlink()
                (bad_root / "pyproject.toml").write_text(
                    '[project]\nversion = ""\n', encoding="utf-8"
                )
                self.assertEqual(
                    desktop_updates.get_installed_version(bad_root), "2.9.9"
                )
                (bad_root / "pyproject.toml").write_text(
                    "[project]\nversion = 123\n", encoding="utf-8"
                )
                self.assertEqual(
                    desktop_updates.get_installed_version(bad_root), "2.9.9"
                )
                (bad_root / "pyproject.toml").write_text(
                    "project = 123\n", encoding="utf-8"
                )
                self.assertEqual(
                    desktop_updates.get_installed_version(bad_root), "2.9.9"
                )
                (bad_root / "pyproject.toml").write_text(
                    "not valid toml ====\n", encoding="utf-8"
                )
                self.assertEqual(
                    desktop_updates.get_installed_version(bad_root), "2.9.9"
                )
            with mock.patch.object(
                desktop_updates.importlib.metadata,
                "version",
                return_value="",
                autospec=True,
            ):
                self.assertEqual(desktop_updates.get_installed_version(None), "0.0.0")
            with mock.patch.object(
                desktop_updates.importlib.metadata,
                "version",
                side_effect=importlib.metadata.PackageNotFoundError("stepcovnet"),
                autospec=True,
            ):
                self.assertEqual(
                    desktop_updates.get_installed_version(bad_root), "0.0.0"
                )

    def test_check_for_app_update_caching_force_draft_msix_and_offline(self) -> None:
        state = {"hits": 0, "status": 200, "payload": {}}

        class _ReleaseHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                state["hits"] += 1
                body = json.dumps(state["payload"]).encode("utf-8")
                self.send_response(int(state["status"]))
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ReleaseHandler)
        url = f"http://127.0.0.1:{srv.server_address[1]}/releases/latest"
        threading.Thread(
            target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = pathlib.Path(tmp)
                app_root = tmp_p / "app_root"
                cache_dir = tmp_p / "cache"
                (app_root / "app").mkdir(parents=True)
                manifest = app_root / "app" / "bundle_manifest.json"
                manifest.write_text('{"version":"2.1.1"}', encoding="utf-8")

                release_url = (
                    "https://github.com/cpuguy96/StepCOVNet/releases/tag/v2.1.2"
                )
                state["payload"] = {
                    "tag_name": "v2.1.2",
                    "html_url": release_url,
                    "body": "## Highlights\n- Spotlight walkthrough and faster cancel",
                    "draft": False,
                    "prerelease": False,
                }
                env = {
                    desktop_updates.UPDATE_CHECK_URL_ENV_VAR: url,
                    desktop_updates.DISABLE_UPDATE_CHECK_ENV_VAR: "",
                    "STEPCOVNET_MSIX": "",
                    "STEPCOVNET_BUNDLE_ROOT": "",
                }
                with mock.patch.dict(os.environ, env, clear=False):
                    # 1. Fresh check hits server and caches result.
                    res1 = desktop_updates.check_for_app_update(
                        app_root=app_root, cache_dir=cache_dir
                    )
                    self.assertTrue(res1["checked"])
                    self.assertTrue(res1["update_available"])
                    self.assertEqual(res1["current_version"], "2.1.1")
                    self.assertEqual(res1["latest_version"], "2.1.2")
                    self.assertEqual(
                        res1["download_url"], desktop_updates.DEFAULT_DOWNLOAD_PAGE_URL
                    )
                    self.assertFalse(res1["cached"])
                    self.assertEqual(state["hits"], 1)

                    # 2. Second check within TTL hits disk cache without network call.
                    res2 = desktop_updates.check_for_app_update(
                        app_root=app_root, cache_dir=cache_dir
                    )
                    self.assertTrue(res2["cached"])
                    self.assertTrue(res2["update_available"])
                    self.assertEqual(state["hits"], 1)

                    # 2b. Tampered cached URLs/types are re-validated & recomputed,
                    # and invalid/unchecked/non-finite/overflowing/future/expired cache bypasses disk.
                    cache_file = cache_dir / desktop_updates.UPDATE_CACHE_FILENAME
                    cached_obj = json.loads(cache_file.read_text(encoding="utf-8"))
                    cached_obj["release_url"] = "https://evil.example/phish"
                    cached_obj["download_url"] = "https://evil.example/malware.exe"
                    cached_obj["latest_version"] = 12345
                    cached_obj["update_available"] = True
                    cached_obj["release_notes"] = ["not-a-str"]
                    cache_file.write_text(json.dumps(cached_obj), encoding="utf-8")
                    res_sanitized = desktop_updates.check_for_app_update(
                        app_root=app_root, cache_dir=cache_dir
                    )
                    self.assertTrue(res_sanitized["cached"])
                    self.assertEqual(res_sanitized["latest_version"], "2.1.1")
                    self.assertFalse(res_sanitized["update_available"])
                    self.assertEqual(res_sanitized["release_notes"], "")
                    self.assertEqual(
                        res_sanitized["release_url"],
                        desktop_updates.DEFAULT_DOWNLOAD_PAGE_URL,
                    )
                    self.assertEqual(
                        res_sanitized["download_url"],
                        desktop_updates.DEFAULT_DOWNLOAD_PAGE_URL,
                    )
                    self.assertEqual(state["hits"], 1)

                    for raw_bad_cache in (
                        "[]",
                        json.dumps({**cached_obj, "checked": False}),
                        json.dumps({**cached_obj, "checked": "false"}),
                        json.dumps({**cached_obj, "checked_at": True}),
                        '{"checked":true,"current_version":"2.1.1","channel":"direct","checked_at":Infinity}',
                        '{"checked":true,"current_version":"2.1.1","channel":"direct","checked_at":NaN}',
                        '{"checked":true,"current_version":"2.1.1","channel":"direct","checked_at":1'
                        + ("0" * 400)
                        + "}",
                        json.dumps(
                            {
                                **cached_obj,
                                "checked_at": float(cached_obj["checked_at"]) + 3600.0,
                            }
                        ),
                        json.dumps(
                            {
                                **cached_obj,
                                "checked_at": float(cached_obj["checked_at"])
                                - desktop_updates.UPDATE_CACHE_TTL_SEC
                                - 1.0,
                            }
                        ),
                    ):
                        hits_before_bad = state["hits"]
                        cache_file.write_text(raw_bad_cache, encoding="utf-8")
                        res_refreshed = desktop_updates.check_for_app_update(
                            app_root=app_root, cache_dir=cache_dir
                        )
                        self.assertFalse(res_refreshed["cached"])
                        self.assertEqual(state["hits"], hits_before_bad + 1)
                    hits_after_poison = state["hits"]

                    # 3. Force check bypasses cache; prerelease is ignored.
                    state["payload"] = {
                        "tag_name": "v2.2.0-rc1",
                        "prerelease": True,
                        "draft": False,
                    }
                    res3 = desktop_updates.check_for_app_update(
                        app_root=app_root, cache_dir=cache_dir, force=True
                    )
                    self.assertTrue(res3["checked"])
                    self.assertFalse(res3["update_available"])
                    self.assertEqual(state["hits"], hits_after_poison + 1)

                    # 4. MSIX channel routes download_url to Microsoft Store listing.
                    state["payload"] = {"tag_name": "v2.1.3", "draft": False}
                    with mock.patch.dict(
                        os.environ, {"STEPCOVNET_MSIX": "1"}, clear=False
                    ):
                        res_msix = desktop_updates.check_for_app_update(
                            app_root=app_root, cache_dir=cache_dir
                        )
                    self.assertTrue(res_msix["update_available"])
                    self.assertEqual(res_msix["channel"], "msix")
                    self.assertEqual(
                        res_msix["download_url"], desktop_updates.DEFAULT_MS_STORE_URL
                    )

                    # 5. Disabled env var returns unchecked silently without
                    # hitting server.
                    hits_before = state["hits"]
                    with mock.patch.dict(
                        os.environ,
                        {desktop_updates.DISABLE_UPDATE_CHECK_ENV_VAR: "1"},
                        clear=False,
                    ):
                        res_dis = desktop_updates.check_for_app_update(
                            app_root=app_root, cache_dir=cache_dir, force=True
                        )
                    self.assertFalse(res_dis["checked"])
                    self.assertEqual(state["hits"], hits_before)

                    # 6. HTTP error fails silently offline-safe.
                    state["status"] = 503
                    res_err = desktop_updates.check_for_app_update(
                        app_root=app_root, cache_dir=cache_dir, force=True
                    )
                    self.assertFalse(res_err["checked"])
                    self.assertFalse(res_err["update_available"])

                    # 7. Blank/symbol-only release notes, corrupt cache,
                    #    non-dict JSON, oversized payload, invalid API scheme,
                    #    and https unreachable fallback.
                    state["status"] = 200
                    state["payload"] = {
                        "tag_name": "v2.1.4",
                        "body": "   \n---\nActual note\n",
                        "draft": False,
                    }
                    (cache_dir / desktop_updates.UPDATE_CACHE_FILENAME).write_text(
                        "{corrupt-cache", encoding="utf-8"
                    )
                    res_notes = desktop_updates.check_for_app_update(
                        app_root=app_root, cache_dir=cache_dir
                    )
                    self.assertEqual(res_notes["release_notes"], "Actual note")

                    state["payload"] = {
                        "tag_name": "v2.1.4",
                        "body": "   \n###\n",
                        "draft": False,
                    }
                    res_empty_notes = desktop_updates.check_for_app_update(
                        app_root=app_root, cache_dir=cache_dir, force=True
                    )
                    self.assertEqual(res_empty_notes["release_notes"], "")

                    state["payload"] = ["not-a-dict"]
                    res_list = desktop_updates.check_for_app_update(
                        app_root=app_root, cache_dir=cache_dir, force=True
                    )
                    self.assertFalse(res_list["checked"])

                    state["payload"] = {"blob": "x" * (300 * 1024)}
                    res_big = desktop_updates.check_for_app_update(
                        app_root=app_root, cache_dir=cache_dir, force=True
                    )
                    self.assertFalse(res_big["checked"])

                    bad_scheme_env = {
                        desktop_updates.UPDATE_CHECK_URL_ENV_VAR: "ftp://bad.example/x"
                    }
                    with mock.patch.dict(os.environ, bad_scheme_env, clear=False):
                        self.assertFalse(
                            desktop_updates.check_for_app_update(
                                app_root=app_root, cache_dir=cache_dir, force=True
                            )["checked"]
                        )

                    unreachable_env = {
                        desktop_updates.UPDATE_CHECK_URL_ENV_VAR: (
                            "https://127.0.0.1:1/x"
                        )
                    }
                    with mock.patch.dict(os.environ, unreachable_env, clear=False):
                        self.assertFalse(
                            desktop_updates.check_for_app_update(
                                app_root=app_root,
                                cache_dir=cache_dir,
                                force=True,
                                timeout_sec=0.5,
                            )["checked"]
                        )
        finally:
            srv.shutdown()
            srv.server_close()

    def test_resolve_release_channel_env_bundle_root_and_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            app_root = tmp_p / "app_root"
            bundle_root = tmp_p / "bundle_root"
            (app_root / "app").mkdir(parents=True)
            (bundle_root / "app").mkdir(parents=True)

            base_env = {
                desktop_updates.RELEASE_CHANNEL_ENV_VAR: "",
                desktop_updates.BUNDLE_ROOT_ENV_VAR: "",
                "STEPCOVNET_APP_ROOT": "",
            }
            with mock.patch.dict(os.environ, base_env, clear=False):
                # Default when no manifest exists.
                self.assertEqual(
                    desktop_updates.resolve_release_channel(app_root), "stable"
                )
                # Invalid JSON, non-dict JSON, and unknown channel fall through safely.
                (app_root / "app" / "bundle_manifest.json").write_text(
                    "{not-json", encoding="utf-8"
                )
                self.assertEqual(
                    desktop_updates.resolve_release_channel(app_root), "stable"
                )
                (app_root / "app" / "bundle_manifest.json").write_text(
                    "[]", encoding="utf-8"
                )
                self.assertEqual(
                    desktop_updates.resolve_release_channel(app_root), "stable"
                )
                (app_root / "app" / "bundle_manifest.json").write_text(
                    json.dumps({"release_channel": "beta"}), encoding="utf-8"
                )
                with mock.patch.dict(
                    os.environ,
                    {
                        desktop_updates.BUNDLE_ROOT_ENV_VAR: str(app_root),
                        "STEPCOVNET_APP_ROOT": str(app_root),
                    },
                    clear=False,
                ):
                    self.assertEqual(
                        desktop_updates.resolve_release_channel(app_root), "stable"
                    )
                    self.assertEqual(
                        desktop_updates.resolve_release_channel(None), "stable"
                    )
                # Manifest marking nightly resolves to nightly.
                (app_root / "app" / "bundle_manifest.json").write_text(
                    json.dumps({"release_channel": "nightly"}), encoding="utf-8"
                )
                self.assertEqual(
                    desktop_updates.resolve_release_channel(app_root), "nightly"
                )
                # Explicit stable in bundle_root takes precedence (MSIX
                # read-only payload).
                (bundle_root / "app" / "bundle_manifest.json").write_text(
                    json.dumps({"release_channel": "stable"}), encoding="utf-8"
                )
                with mock.patch.dict(
                    os.environ,
                    {
                        desktop_updates.BUNDLE_ROOT_ENV_VAR: str(bundle_root),
                        "STEPCOVNET_APP_ROOT": str(app_root),
                    },
                    clear=False,
                ):
                    self.assertEqual(
                        desktop_updates.resolve_release_channel(app_root), "stable"
                    )
                # Explicit env var overrides manifest.
                with mock.patch.dict(
                    os.environ,
                    {desktop_updates.RELEASE_CHANNEL_ENV_VAR: "nightly"},
                    clear=False,
                ):
                    self.assertEqual(
                        desktop_updates.resolve_release_channel(bundle_root), "nightly"
                    )


if __name__ == "__main__":
    unittest.main()
