from __future__ import annotations

import contextlib
import io
import pathlib
import subprocess
import tempfile
import unittest
from unittest import mock

from tools.release import appimage_zsync, unix_installers


class AppImageZsyncTest(unittest.TestCase):
    def test_validate_and_build_zsync_update_info(self) -> None:
        stable_ui, stable_name = appimage_zsync.build_github_releases_zsync_update_info(
            repo="cpuguy96/StepCOVNet",
            channel="stable",
        )
        self.assertEqual(
            stable_ui,
            "gh-releases-zsync|cpuguy96|StepCOVNet|latest|StepCOVNet-x86_64.AppImage.zsync",
        )
        self.assertEqual(stable_name, "StepCOVNet-x86_64.AppImage")

        none_ui, none_name = appimage_zsync.build_github_releases_zsync_update_info(
            repo="cpuguy96/StepCOVNet",
            channel="none",
        )
        self.assertEqual(none_ui, stable_ui)
        self.assertEqual(none_name, stable_name)

        nightly_ui, nightly_name = (
            appimage_zsync.build_github_releases_zsync_update_info(
                repo="cpuguy96/StepCOVNet",
                channel="nightly",
            )
        )
        self.assertEqual(
            nightly_ui,
            "gh-releases-zsync|cpuguy96|StepCOVNet|nightly|StepCOVNet-nightly-x86_64.AppImage.zsync",
        )
        self.assertEqual(nightly_name, "StepCOVNet-nightly-x86_64.AppImage")

        self.assertEqual(
            appimage_zsync.validate_update_info(f"  {stable_ui}  "),
            stable_ui,
        )
        self.assertEqual(
            appimage_zsync.validate_update_info(
                "zsync|https://example.com/App.AppImage.zsync"
            ),
            "zsync|https://example.com/App.AppImage.zsync",
        )

        for bad_ui in (
            "   ",
            "gh-releases-zsync|owner|repo|latest|App name.zsync",
            "gh-releases-zsync|owner|repo|latest|App\x00.zsync",
            "gh-releases-zsync|owner|repo|latest|App\x7f.zsync",
            "bintray-zsync|owner|repo|pkg|file.zsync",
            "zsync|",
            "gh-releases-zsync|owner|repo|latest",
            "gh-releases-zsync|owner||latest|file.zsync",
        ):
            with self.assertRaises(ValueError):
                appimage_zsync.validate_update_info(bad_ui)

        with self.assertRaisesRegex(ValueError, "Invalid GitHub repository"):
            appimage_zsync.build_github_releases_zsync_update_info(
                repo="not-a-repo",
                channel="stable",
            )
        with self.assertRaisesRegex(ValueError, "Unsupported release channel"):
            appimage_zsync.build_github_releases_zsync_update_info(
                repo="cpuguy96/StepCOVNet",
                channel="beta",
            )

    def test_validate_zsync_file_url(self) -> None:
        self.assertEqual(
            appimage_zsync.validate_zsync_file_url("  StepCOVNet-x86_64.AppImage  "),
            ("StepCOVNet-x86_64.AppImage", False),
        )
        self.assertEqual(
            appimage_zsync.validate_zsync_file_url(
                "https://example.com/releases/StepCOVNet-x86_64.AppImage"
            ),
            ("https://example.com/releases/StepCOVNet-x86_64.AppImage", True),
        )
        for bad_url in (
            "   ",
            "bad name.AppImage",
            "App\x7f.AppImage",
            "--file-url=evil",
            "https://",
            "../evil.AppImage",
            "a/b.AppImage",
        ):
            with self.assertRaises(ValueError):
                appimage_zsync.validate_zsync_file_url(bad_url)

    def test_generate_zsync_file_success_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            img = tmp_p / "StepCOVNet-2.1.0-x86_64.AppImage"
            img.write_bytes(b"\x7fELF-appimage")
            zsync_dst = tmp_p / "out" / "StepCOVNet-2.1.0-x86_64.AppImage.zsync"
            observed_cmds: list[list[str]] = []

            def _fake_zsyncmake(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                observed_cmds.append(list(cmd))
                out_idx = cmd.index("-o") + 1
                pathlib.Path(cmd[out_idx]).write_bytes(
                    b"zsync: 0.6.2\n"
                    b"Filename: StepCOVNet-x86_64.AppImage\n"
                    b"URL: StepCOVNet-x86_64.AppImage\n\n"
                    b"BLOCKDATA"
                )
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="", stderr=""
                )

            with mock.patch.object(
                appimage_zsync.subprocess,
                "run",
                side_effect=_fake_zsyncmake,
                autospec=True,
            ):
                produced = appimage_zsync.generate_zsync_file(
                    appimage_path=img,
                    zsync_path=zsync_dst,
                    target_filename="StepCOVNet-x86_64.AppImage",
                    zsyncmake_bin="/usr/bin/zsyncmake",
                )
            self.assertEqual(produced, zsync_dst.resolve())
            self.assertTrue(produced.read_bytes().startswith(b"zsync: "))
            self.assertEqual(
                observed_cmds[0],
                [
                    "/usr/bin/zsyncmake",
                    "-f",
                    "StepCOVNet-x86_64.AppImage",
                    "-u",
                    "StepCOVNet-x86_64.AppImage",
                    "-o",
                    str(zsync_dst.resolve().with_name(f"{zsync_dst.name}.tmp")),
                    str(img.resolve()),
                ],
            )

            with self.assertRaisesRegex(FileNotFoundError, "AppImage not found"):
                appimage_zsync.generate_zsync_file(
                    appimage_path=tmp_p / "missing.AppImage",
                    zsync_path=zsync_dst,
                    target_filename="StepCOVNet-x86_64.AppImage",
                    zsyncmake_bin="/usr/bin/zsyncmake",
                )

            for bad_name in (
                "../evil.AppImage",
                "a/b.AppImage",
                "bad name.AppImage",
            ):
                with self.assertRaises(ValueError):
                    appimage_zsync.generate_zsync_file(
                        appimage_path=img,
                        zsync_path=zsync_dst,
                        target_filename=bad_name,
                        zsyncmake_bin="/usr/bin/zsyncmake",
                    )
            with self.assertRaisesRegex(ValueError, "Unsafe zsync target"):
                appimage_zsync.generate_zsync_file(
                    appimage_path=img,
                    zsync_path=zsync_dst,
                    target_filename="https://example.com/App.AppImage",
                    zsyncmake_bin="/usr/bin/zsyncmake",
                )

            with (
                mock.patch.object(
                    appimage_zsync.shutil,
                    "which",
                    return_value=None,
                    autospec=True,
                ),
                self.assertRaisesRegex(FileNotFoundError, "zsyncmake not found"),
            ):
                appimage_zsync.generate_zsync_file(
                    appimage_path=img,
                    zsync_path=zsync_dst,
                    target_filename="StepCOVNet-x86_64.AppImage",
                )

            with (
                mock.patch.object(
                    appimage_zsync.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        args=[], returncode=1, stdout="", stderr="disk full"
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "zsyncmake failed"),
            ):
                appimage_zsync.generate_zsync_file(
                    appimage_path=img,
                    zsync_path=zsync_dst,
                    target_filename="StepCOVNet-x86_64.AppImage",
                    zsyncmake_bin="/usr/bin/zsyncmake",
                )

            def _timeout_after_partial(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                pathlib.Path(cmd[cmd.index("-o") + 1]).write_bytes(b"partial")
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=1.0)

            tmp_zsync = zsync_dst.resolve().with_name(f"{zsync_dst.name}.tmp")
            with (
                mock.patch.object(
                    appimage_zsync.subprocess,
                    "run",
                    side_effect=_timeout_after_partial,
                    autospec=True,
                ),
                self.assertRaises(subprocess.TimeoutExpired),
            ):
                appimage_zsync.generate_zsync_file(
                    appimage_path=img,
                    zsync_path=zsync_dst,
                    target_filename="StepCOVNet-x86_64.AppImage",
                    zsyncmake_bin="/usr/bin/zsyncmake",
                )
            self.assertFalse(tmp_zsync.exists())

            def _bad_zsync(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                out_idx = cmd.index("-o") + 1
                pathlib.Path(cmd[out_idx]).write_bytes(b"NOT_ZSYNC")
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="", stderr=""
                )

            with (
                mock.patch.object(
                    appimage_zsync.subprocess,
                    "run",
                    side_effect=_bad_zsync,
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "valid zsync control file"),
            ):
                appimage_zsync.generate_zsync_file(
                    appimage_path=img,
                    zsync_path=zsync_dst,
                    target_filename="StepCOVNet-x86_64.AppImage",
                    zsyncmake_bin="/usr/bin/zsyncmake",
                )

            with (
                mock.patch.object(
                    appimage_zsync.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        args=[], returncode=0, stdout="", stderr=""
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "valid zsync control file"),
            ):
                appimage_zsync.generate_zsync_file(
                    appimage_path=img,
                    zsync_path=zsync_dst,
                    target_filename="StepCOVNet-x86_64.AppImage",
                    zsyncmake_bin="/usr/bin/zsyncmake",
                )

    def test_build_linux_appimage_zsync_modes_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            stage = tmp_p / "stage_zsync"
            (stage / "app").mkdir(parents=True)
            out_dir = tmp_p / "dist"
            update_info = (
                "gh-releases-zsync|cpuguy96|StepCOVNet|latest|"
                "StepCOVNet-x86_64.AppImage.zsync"
            )
            observed_cmds: list[list[str]] = []
            observed_cwds: list[object] = []

            def _which_with_zsync(name: str) -> str | None:
                return "/usr/bin/zsyncmake" if name == "zsyncmake" else None

            def _fake_subprocess(
                cmd: list[str], **kw: object
            ) -> subprocess.CompletedProcess[str]:
                observed_cmds.append(list(cmd))
                observed_cwds.append(kw.get("cwd"))
                if cmd[0].endswith("appimagetool"):
                    out_img = pathlib.Path(cmd[-1])
                    out_img.write_bytes(b"\x7fELF-appimage-zsync")
                    pathlib.Path(f"{out_img}.zsync").write_bytes(
                        b"zsync: 0.6.2\n"
                        b"Filename: StepCOVNet-2.1.0-x86_64.AppImage\n"
                        b"URL: StepCOVNet-2.1.0-x86_64.AppImage\n\n"
                        b"APPIMAGETOOL_BODY"
                    )
                elif cmd[0] == "/usr/bin/zsyncmake":
                    out_idx = cmd.index("-o") + 1
                    target = cmd[cmd.index("-f") + 1]
                    pathlib.Path(cmd[out_idx]).write_bytes(
                        f"zsync: 0.6.2\nFilename: {target}\nURL: {target}\n\nBODY".encode()
                    )
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="", stderr=""
                )

            # 1) Plain target filename generates .zsync via zsyncmake without --file-url.
            with (
                mock.patch.object(
                    unix_installers.subprocess,
                    "run",
                    side_effect=_fake_subprocess,
                    autospec=True,
                ),
                mock.patch.object(
                    appimage_zsync.shutil,
                    "which",
                    side_effect=_which_with_zsync,
                    autospec=True,
                ),
            ):
                res = unix_installers.build_linux_appimage(
                    staging_dir=stage,
                    output_dir=out_dir,
                    version="2.1.0",
                    wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
                    python_version="3.13",
                    stamp_id="s1",
                    appimagetool_bin="./relative/appimagetool",
                    update_info=update_info,
                    zsync_file_url="StepCOVNet-x86_64.AppImage",
                )
            self.assertIsNotNone(res.zsync_path)
            assert res.zsync_path is not None
            self.assertEqual(
                res.zsync_path.name, "StepCOVNet-2.1.0-x86_64.AppImage.zsync"
            )
            zsync_text = res.zsync_path.read_text(encoding="utf-8")
            self.assertIn("Filename: StepCOVNet-x86_64.AppImage", zsync_text)
            self.assertIn("URL: StepCOVNet-x86_64.AppImage", zsync_text)
            self.assertTrue(pathlib.Path(observed_cmds[0][0]).is_absolute())
            self.assertNotIn("--file-url", observed_cmds[0])
            self.assertEqual(observed_cwds[0], out_dir.resolve())

            # 2) Plain target filename fails loudly if zsyncmake is missing.
            with (
                mock.patch.object(
                    unix_installers.subprocess,
                    "run",
                    side_effect=_fake_subprocess,
                    autospec=True,
                ),
                mock.patch.object(
                    appimage_zsync.shutil,
                    "which",
                    return_value=None,
                    autospec=True,
                ),
                self.assertRaisesRegex(FileNotFoundError, "zsyncmake not found"),
            ):
                unix_installers.build_linux_appimage(
                    staging_dir=stage,
                    output_dir=out_dir,
                    version="2.1.0",
                    wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
                    python_version="3.13",
                    stamp_id="s1",
                    appimagetool_bin="appimagetool",
                    update_info=update_info,
                    zsync_file_url="StepCOVNet-x86_64.AppImage",
                )

            # 3) HTTP(S) zsync_file_url passes --file-url directly to appimagetool.
            observed_cmds.clear()
            with mock.patch.object(
                unix_installers.subprocess,
                "run",
                side_effect=_fake_subprocess,
                autospec=True,
            ):
                res_http = unix_installers.build_linux_appimage(
                    staging_dir=stage,
                    output_dir=tmp_p / "http_dist",
                    version="2.1.0",
                    wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
                    python_version="3.13",
                    stamp_id="s1",
                    appimagetool_bin="appimagetool",
                    update_info=update_info,
                    zsync_file_url="https://example.com/StepCOVNet-x86_64.AppImage",
                )
            self.assertIsNotNone(res_http.zsync_path)
            self.assertEqual(len(observed_cmds), 1)
            self.assertEqual(observed_cmds[0][0], "appimagetool")
            self.assertIn("--file-url", observed_cmds[0])
            self.assertIn(
                "https://example.com/StepCOVNet-x86_64.AppImage", observed_cmds[0]
            )

            # 4) update_info without zsync_file_url preserves appimagetool's .zsync.
            observed_cmds.clear()
            with mock.patch.object(
                unix_installers.subprocess,
                "run",
                side_effect=_fake_subprocess,
                autospec=True,
            ):
                res_plain = unix_installers.build_linux_appimage(
                    staging_dir=stage,
                    output_dir=tmp_p / "plain_dist",
                    version="2.1.0",
                    wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
                    python_version="3.13",
                    stamp_id="s1",
                    appimagetool_bin="/usr/local/bin/appimagetool",
                    update_info=update_info,
                )
            self.assertIsNotNone(res_plain.zsync_path)
            assert res_plain.zsync_path is not None
            self.assertEqual(len(observed_cmds), 1)
            self.assertNotIn("--file-url", observed_cmds[0])
            self.assertIn(
                "APPIMAGETOOL_BODY", res_plain.zsync_path.read_text(encoding="utf-8")
            )

            # 5) CLI --update-info + --zsync-file-url into a fresh output dir.
            observed_cmds.clear()
            cli_out = tmp_p / "cli_dist"
            with (
                mock.patch.object(
                    unix_installers.subprocess,
                    "run",
                    side_effect=_fake_subprocess,
                    autospec=True,
                ),
                mock.patch.object(
                    appimage_zsync.shutil,
                    "which",
                    side_effect=_which_with_zsync,
                    autospec=True,
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = unix_installers.main(
                    [
                        "--platform",
                        "linux-x64",
                        "--staging-dir",
                        str(stage),
                        "--output-dir",
                        str(cli_out),
                        "--version",
                        "2.1.0",
                        "--wheel-filename",
                        "stepcovnet-2.1.0-py3-none-any.whl",
                        "--stamp-id",
                        "s1",
                        "--tool-bin",
                        "/usr/local/bin/appimagetool",
                        "--update-info",
                        update_info,
                        "--zsync-file-url",
                        "StepCOVNet-nightly-x86_64.AppImage",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(observed_cmds), 2)
            cli_zsync = cli_out / "StepCOVNet-2.1.0-x86_64.AppImage.zsync"
            self.assertIn(
                "Filename: StepCOVNet-nightly-x86_64.AppImage",
                cli_zsync.read_text(encoding="utf-8"),
            )

            # 6) zsync_file_url without update_info or invalid values fail upfront.
            with self.assertRaisesRegex(ValueError, "requires update_info"):
                unix_installers.build_linux_appimage(
                    staging_dir=stage,
                    output_dir=out_dir,
                    version="2.1.0",
                    wheel_filename="w.whl",
                    python_version="3.13",
                    stamp_id="s1",
                    appimagetool_bin="/usr/local/bin/appimagetool",
                    zsync_file_url="StepCOVNet-x86_64.AppImage",
                )
            with self.assertRaisesRegex(ValueError, "Unsafe zsync target"):
                unix_installers.build_linux_appimage(
                    staging_dir=stage,
                    output_dir=out_dir,
                    version="2.1.0",
                    wheel_filename="w.whl",
                    python_version="3.13",
                    stamp_id="s1",
                    appimagetool_bin="/usr/local/bin/appimagetool",
                    update_info=update_info,
                    zsync_file_url="../evil.AppImage",
                )

            # 7) Stale .zsync is removed when building without update_info.
            stale_zsync = out_dir / "StepCOVNet-2.1.0-x86_64.AppImage.zsync"
            stale_zsync.write_bytes(b"zsync: stale\n\n")

            def _appimage_only(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                pathlib.Path(cmd[-1]).write_bytes(b"\x7fELF-appimage-no-zsync")
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="", stderr=""
                )

            with mock.patch.object(
                unix_installers.subprocess,
                "run",
                side_effect=_appimage_only,
                autospec=True,
            ):
                res_no_ui = unix_installers.build_linux_appimage(
                    staging_dir=stage,
                    output_dir=out_dir,
                    version="2.1.0",
                    wheel_filename="w.whl",
                    python_version="3.13",
                    stamp_id="s1",
                    appimagetool_bin="/usr/local/bin/appimagetool",
                )
            self.assertIsNone(res_no_ui.zsync_path)
            self.assertFalse(stale_zsync.exists())


if __name__ == "__main__":
    unittest.main()
