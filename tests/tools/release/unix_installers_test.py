from __future__ import annotations

import contextlib
import hashlib
import io
import pathlib
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from tools.release import unix_installers


def _make_fake_png(width: int = 512, height: int = 512) -> bytes:
    ihdr_len = struct.pack(">I", 13)
    ihdr_body = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + ihdr_len + b"IHDR" + ihdr_body + b"\x00" * 4


_FAKE_PNG_512 = _make_fake_png(512, 512)


class UnixTemplatesAndIcnsTest(unittest.TestCase):
    def test_build_icns_from_png_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            png = tmp_p / "icon.png"
            png.write_bytes(_FAKE_PNG_512)
            icns = unix_installers.build_icns_from_png(
                png, tmp_p / "out" / "AppIcon.icns"
            )
            data = icns.read_bytes()
            self.assertEqual(data[:4], b"icns")
            total_len = struct.unpack(">I", data[4:8])[0]
            self.assertEqual(total_len, len(data))
            self.assertEqual(data[8:12], b"ic09")
            self.assertEqual(data[16:], _FAKE_PNG_512)

            with self.assertRaises(FileNotFoundError):
                unix_installers.build_icns_from_png(
                    tmp_p / "missing.png", tmp_p / "x.icns"
                )

            not_png = tmp_p / "bad.png"
            not_png.write_bytes(b"NOTPNG")
            with self.assertRaisesRegex(ValueError, "valid PNG"):
                unix_installers.build_icns_from_png(not_png, tmp_p / "x.icns")

            wrong_dim = tmp_p / "small.png"
            wrong_dim.write_bytes(_make_fake_png(256, 256))
            with self.assertRaisesRegex(ValueError, "512x512"):
                unix_installers.build_icns_from_png(wrong_dim, tmp_p / "x.icns")

    def test_plist_desktop_entry_and_bash_syntax(self) -> None:
        plist_icon = unix_installers.render_macos_info_plist(
            version="2.1.0", has_icon=True
        )
        self.assertIn("<string>AppIcon</string>", plist_icon)
        self.assertIn("<string>2.1.0</string>", plist_icon)

        plist_no_icon = unix_installers.render_macos_info_plist(
            version="2.1.0", has_icon=False
        )
        self.assertNotIn("CFBundleIconFile", plist_no_icon)

        desktop = unix_installers.render_linux_desktop_entry(version="2.1.0")
        self.assertIn("Exec=AppRun", desktop)
        self.assertIn("Icon=stepcovnet", desktop)
        self.assertIn("X-AppImage-Version=2.1.0", desktop)

        mac_script = unix_installers.render_macos_app_launcher(
            wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
            python_version="3.13",
            stamp_id="2.1.0_py3.13_aaa_bbb",
        )
        lin_script = unix_installers.render_linux_apprun(
            wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
            python_version="3.13",
            stamp_id="2.1.0_py3.13_aaa_bbb",
        )
        for label, script in (("macos", mac_script), ("linux", lin_script)):
            res = subprocess.run(
                ["bash", "-n"],
                input=script,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"{label} bash -n failed: {res.stderr}")
            self.assertIn(
                'EXPECTED_STAMP="2.1.0_py3.13_aaa_bbb_${TORCH_BACKEND}"', script
            )
            self.assertIn("export HF_HUB_DISABLE_SYMLINKS_WARNING=1", script)
            self.assertIn('rm -rf "$DATA_DIR/cache/uv_cache"', script)
            self.assertIn("--gpu)", script)
            self.assertIn(".venv/.stepcovnet-stamp", script)
            self.assertIn("EXPLICIT_BACKEND=0", script)
            self.assertIn('${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}', script)
        self.assertIn('TORCH_BACKEND="auto"', mac_script)
        self.assertIn('TORCH_BACKEND="cpu"', lin_script)
        self.assertIn("Library/Application Support/StepCOVNet", mac_script)
        self.assertIn("printf 'exec %q'", mac_script)
        self.assertIn("[1/4] Python 3.13", mac_script)
        self.assertIn("[4/4] Launch", mac_script)
        self.assertIn("zenity --progress", lin_script)
        self.assertIn("kdialog --progressbar", lin_script)
        self.assertIn("StepCOVNet Setup", lin_script)
        self.assertIn("sub_rc=$?", lin_script)

    def test_linux_apprun_headless_and_zenity_error_propagation(self) -> None:
        script = unix_installers.render_linux_apprun(
            wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
            python_version="3.13",
            stamp_id="2.1.0_py3.13_aaa_bbb",
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            bundle = tmp_p / "bundle"
            data_dir = tmp_p / "data"
            fake_bin = tmp_p / "fake_bin"
            (bundle / "app").mkdir(parents=True)
            (bundle / "bin").mkdir(parents=True)
            fake_bin.mkdir(parents=True)

            apprun = bundle / "AppRun"
            apprun.write_text(script, encoding="utf-8")
            apprun.chmod(0o755)

            # Stub uv to create .venv/bin/python on venv step and echo args.
            fake_uv = bundle / "bin" / "uv"
            fake_uv.write_text(
                "#!/usr/bin/env bash\n"
                'if [[ "$1" == "venv" ]]; then\n'
                '    mkdir -p "$2/bin"\n'
                '    printf "#!/usr/bin/env bash\\necho LAUNCHED:%s\\n" "\\$*" > "$2/bin/python"\n'
                '    chmod +x "$2/bin/python"\n'
                "fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            fake_uv.chmod(0o755)

            # Headless run (no DISPLAY/WAYLAND_DISPLAY) prunes cache/uv_cache after setup.
            stale_uv = data_dir / "cache" / "uv_cache"
            stale_uv.mkdir(parents=True)
            (stale_uv / "wheel.whl").write_bytes(b"whl")
            env_headless = {
                "PATH": "/usr/bin:/bin",
                "HOME": str(tmp_p),
                "STEPCOVNET_APP_ROOT": str(data_dir),
            }
            res_ok = subprocess.run(
                ["bash", str(apprun)],
                env=env_headless,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_ok.returncode, 0, res_ok.stderr)
            self.assertIn("[1/4] Python 3.13", res_ok.stdout)
            self.assertIn("LAUNCHED:", res_ok.stdout)
            stamp_file = data_dir / ".venv" / ".stepcovnet-stamp"
            self.assertTrue(stamp_file.is_file())
            self.assertFalse(stale_uv.exists())

            # Opt-in GPU / custom backend stamp (e.g. cu124) must be preserved on plain launch.
            stamp_file.write_text("2.1.0_py3.13_aaa_bbb_cu124\n", encoding="utf-8")
            fake_uv.write_text("#!/usr/bin/env bash\nexit 99\n", encoding="utf-8")
            res_keep_gpu = subprocess.run(
                ["bash", str(apprun)],
                env=env_headless,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_keep_gpu.returncode, 0, res_keep_gpu.stderr)
            self.assertIn("LAUNCHED:", res_keep_gpu.stdout)

            # Self-contained bundled Python fast path launches directly without touching uv
            # and strips inherited PYTHONHOME/PYTHONPATH.
            bundled_py = bundle / "usr" / "python" / "bin" / "python3"
            bundled_py.parent.mkdir(parents=True, exist_ok=True)
            bundled_py.write_text(
                '#!/usr/bin/env bash\necho "BUNDLED:$PYWEBVIEW_GUI:$QT_API:${PYTHONHOME:-}:${PYTHONPATH:-}:$*"\n',
                encoding="utf-8",
            )
            bundled_py.chmod(0o755)
            bundled_data = tmp_p / "data_bundled"
            res_bundled = subprocess.run(
                ["bash", str(apprun)],
                env={
                    "PATH": "/usr/bin:/bin",
                    "HOME": str(tmp_p),
                    "PYTHONHOME": "/usr/bad-python",
                    "PYTHONPATH": "/usr/bad-site",
                    "STEPCOVNET_APP_ROOT": str(bundled_data),
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_bundled.returncode, 0, res_bundled.stderr)
            self.assertIn("BUNDLED:qt:pyside6:::", res_bundled.stdout)
            self.assertTrue(
                (bundled_data / "app" / ".stepcovnet-bundle-stamp").is_file()
            )
            # Explicit --cpu updates any existing GPU stamp and uses bundled Python.
            (bundled_data / ".venv").mkdir(parents=True)
            (bundled_data / ".venv" / ".stepcovnet-stamp").write_text(
                "2.1.0_py3.13_aaa_bbb_auto\n", encoding="utf-8"
            )
            res_cpu = subprocess.run(
                ["bash", str(apprun), "--cpu"],
                env={
                    "PATH": "/usr/bin:/bin",
                    "HOME": str(tmp_p),
                    "STEPCOVNET_APP_ROOT": str(bundled_data),
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_cpu.returncode, 0, res_cpu.stderr)
            self.assertIn("BUNDLED:qt:pyside6:::", res_cpu.stdout)
            self.assertEqual(
                (bundled_data / ".venv" / ".stepcovnet-stamp")
                .read_text(encoding="utf-8")
                .strip(),
                "2.1.0_py3.13_aaa_bbb_cpu",
            )
            # --reinstall on bundled CPU clears stale .venv and launches bundled Python offline.
            res_reinstall = subprocess.run(
                ["bash", str(apprun), "--reinstall"],
                env={
                    "PATH": "/usr/bin:/bin",
                    "HOME": str(tmp_p),
                    "STEPCOVNET_APP_ROOT": str(bundled_data),
                },
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_reinstall.returncode, 0, res_reinstall.stderr)
            self.assertIn("BUNDLED:qt:pyside6:::", res_reinstall.stdout)
            self.assertFalse((bundled_data / ".venv").exists())
            # Remove bundled_py before testing thin-AppImage zenity error path.
            bundled_py.unlink()

            # GUI run with stubbed zenity and failing uv: error code 7 must propagate!
            zenity_stub = fake_bin / "zenity"
            zenity_stub.write_text(
                "#!/usr/bin/env bash\n"
                'if [[ "${1:-}" == "--progress" ]]; then cat > /dev/null; fi\n'
                "exit 0\n",
                encoding="utf-8",
            )
            zenity_stub.chmod(0o755)
            fake_uv.write_text("#!/usr/bin/env bash\nexit 7\n", encoding="utf-8")
            env_zenity = {
                "PATH": f"{fake_bin}:/usr/bin:/bin",
                "HOME": str(tmp_p),
                "DISPLAY": ":0",
                "STEPCOVNET_APP_ROOT": str(tmp_p / "data_fail"),
            }
            res_fail = subprocess.run(
                ["bash", str(apprun)],
                env=env_zenity,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            self.assertEqual(res_fail.returncode, 7, res_fail.stderr)


class BuildMacosDmgAndLinuxAppImageTest(unittest.TestCase):
    def test_build_macos_dmg_hdiutil_xorriso_overwrite_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            stage = tmp_p / "stage_mac"
            (stage / "app").mkdir(parents=True)
            (stage / "bin").mkdir(parents=True)
            (stage / "bin" / "uv").write_bytes(b"mach-o-uv")
            for lic_name in (
                "LICENSE",
                "NOTICE",
                "LICENSE-WEIGHTS",
                "THIRD_PARTY_LICENSES.md",
            ):
                (stage / lic_name).write_text(f"{lic_name}\n", encoding="utf-8")
            icon_png = tmp_p / "icon.png"
            icon_png.write_bytes(_FAKE_PNG_512)
            out_dir = tmp_p / "dist"
            observed_cmds: list[list[str]] = []
            expect_licenses = True

            def _fake_dmg_tool(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                observed_cmds.append(list(cmd))
                if pathlib.Path(cmd[0]).name == "hdiutil":
                    dmg_out = pathlib.Path(cmd[-1])
                    dmg_root = pathlib.Path(cmd[cmd.index("-srcfolder") + 1])
                else:
                    dmg_out = pathlib.Path(cmd[cmd.index("-o") + 1])
                    dmg_root = pathlib.Path(cmd[-1])
                app_dir = dmg_root / "StepCOVNet.app"
                assert (app_dir / "Contents" / "Info.plist").is_file()
                assert (app_dir / "Contents" / "MacOS" / "StepCOVNet").is_file()
                if expect_licenses:
                    for lic_name in (
                        "LICENSE",
                        "NOTICE",
                        "LICENSE-WEIGHTS",
                        "THIRD_PARTY_LICENSES.md",
                    ):
                        assert (app_dir / "Contents" / "Resources" / lic_name).is_file()
                assert (dmg_root / "Applications").is_symlink()
                dmg_out.write_bytes(b"UDZO-DMG-BYTES")
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="", stderr=""
                )

            with mock.patch.object(
                unix_installers.subprocess,
                "run",
                side_effect=_fake_dmg_tool,
                autospec=True,
            ):
                # Explicit hdiutil path uses UDZO format.
                res = unix_installers.build_macos_dmg(
                    staging_dir=stage,
                    output_dir=out_dir,
                    version="2.1.0",
                    wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
                    python_version="3.13",
                    stamp_id="s1",
                    icon_png=icon_png,
                    dmg_tool_bin="/usr/bin/hdiutil",
                )
                self.assertEqual(
                    res.artifact_path.name, "StepCOVNet-2.1.0-macos-arm64.dmg"
                )
                self.assertEqual(
                    res.artifact_sha256,
                    hashlib.sha256(b"UDZO-DMG-BYTES").hexdigest(),
                )
                self.assertIn("UDZO", observed_cmds[-1])

                # Auto-detect hdiutil on darwin.
                with (
                    mock.patch.object(unix_installers.sys, "platform", "darwin"),
                    mock.patch.object(
                        unix_installers.shutil,
                        "which",
                        side_effect=lambda name: (
                            "/usr/bin/hdiutil" if name == "hdiutil" else None
                        ),
                        autospec=True,
                    ),
                ):
                    res_darwin = unix_installers.build_macos_dmg(
                        staging_dir=stage,
                        output_dir=out_dir,
                        version="2.1.0",
                        wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
                        python_version="3.13",
                        stamp_id="s1",
                    )
                self.assertTrue(res_darwin.artifact_path.is_file())

                # Fallback to xorriso on Linux via CLI main() without icon_png or bin/uv.
                expect_licenses = False
                stage_minimal = tmp_p / "stage_mac_min"
                (stage_minimal / "app").mkdir(parents=True)
                stdout = io.StringIO()
                with (
                    mock.patch.object(unix_installers.sys, "platform", "linux"),
                    mock.patch.object(
                        unix_installers.shutil,
                        "which",
                        side_effect=lambda name: (
                            "/usr/bin/xorriso" if name == "xorriso" else None
                        ),
                        autospec=True,
                    ),
                    contextlib.redirect_stdout(stdout),
                ):
                    rc = unix_installers.main(
                        [
                            "--platform",
                            "macos-arm64",
                            "--staging-dir",
                            str(stage_minimal),
                            "--output-dir",
                            str(out_dir),
                            "--version",
                            "2.1.0",
                            "--wheel-filename",
                            "stepcovnet-2.1.0-py3-none-any.whl",
                            "--stamp-id",
                            "s1",
                        ]
                    )
                self.assertEqual(rc, 0)
                self.assertIn("StepCOVNet-2.1.0-macos-arm64.dmg", stdout.getvalue())
                self.assertIn("-hfsplus", observed_cmds[-1])

            with self.assertRaises(FileNotFoundError):
                unix_installers.build_macos_dmg(
                    staging_dir=tmp_p / "missing",
                    output_dir=out_dir,
                    version="2.1.0",
                    wheel_filename="w.whl",
                    python_version="3.13",
                    stamp_id="s1",
                    dmg_tool_bin="/usr/bin/xorriso",
                )

            with (
                mock.patch.object(unix_installers.sys, "platform", "darwin"),
                mock.patch.object(
                    unix_installers.shutil, "which", return_value=None, autospec=True
                ),
                self.assertRaisesRegex(FileNotFoundError, "hdiutil"),
            ):
                unix_installers.build_macos_dmg(
                    staging_dir=stage,
                    output_dir=out_dir,
                    version="2.1.0",
                    wheel_filename="w.whl",
                    python_version="3.13",
                    stamp_id="s1",
                )

            with (
                mock.patch.object(
                    unix_installers.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        args=[], returncode=1, stdout="", stderr="boom"
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "DMG build failed"),
            ):
                unix_installers.build_macos_dmg(
                    staging_dir=stage,
                    output_dir=out_dir,
                    version="2.1.0",
                    wheel_filename="w.whl",
                    python_version="3.13",
                    stamp_id="s1",
                    dmg_tool_bin="/usr/bin/xorriso",
                )

            with (
                mock.patch.object(
                    unix_installers.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        args=[], returncode=0, stdout="", stderr=""
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "non-empty macOS .dmg"),
            ):
                unix_installers.build_macos_dmg(
                    staging_dir=stage,
                    output_dir=out_dir / "empty_dmg",
                    version="2.1.0",
                    wheel_filename="w.whl",
                    python_version="3.13",
                    stamp_id="s1",
                    dmg_tool_bin="/usr/bin/xorriso",
                )

    def test_build_linux_appimage_success_cli_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            stage = tmp_p / "stage_lin"
            (stage / "app").mkdir(parents=True)
            (stage / "bin").mkdir(parents=True)
            (stage / "bin" / "uv").write_bytes(b"\x7fELF-uv")
            for lic_name in (
                "LICENSE",
                "NOTICE",
                "LICENSE-WEIGHTS",
                "THIRD_PARTY_LICENSES.md",
            ):
                (stage / lic_name).write_text(f"{lic_name}\n", encoding="utf-8")
            icon_png = tmp_p / "icon.png"
            icon_png.write_bytes(_FAKE_PNG_512)
            out_dir = tmp_p / "dist"
            observed_env: list[tuple[str, str]] = []
            expect_appimage_licenses = True

            def _fake_appimagetool(
                cmd: list[str], **kw: object
            ) -> subprocess.CompletedProcess[str]:
                env = kw.get("env")
                assert isinstance(env, dict)
                observed_env.append((env["APPIMAGE_EXTRACT_AND_RUN"], env["ARCH"]))
                appdir = pathlib.Path(cmd[-2])
                out_img = pathlib.Path(cmd[-1])
                assert (appdir / "AppRun").is_file()
                assert (appdir / "stepcovnet.desktop").is_file()
                assert (
                    appdir / "usr" / "share" / "applications" / "stepcovnet.desktop"
                ).is_file()
                assert (
                    appdir
                    / "usr"
                    / "share"
                    / "metainfo"
                    / "net.stepcov.desktop.appdata.xml"
                ).is_file()
                if expect_appimage_licenses:
                    for lic_name in (
                        "LICENSE",
                        "NOTICE",
                        "LICENSE-WEIGHTS",
                        "THIRD_PARTY_LICENSES.md",
                    ):
                        assert (appdir / lic_name).is_file()
                        assert (
                            appdir
                            / "usr"
                            / "share"
                            / "licenses"
                            / "stepcovnet"
                            / lic_name
                        ).is_file()
                out_img.write_bytes(b"\x7fELF-appimage-bytes")
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="ok", stderr=""
                )

            with mock.patch.object(
                unix_installers.subprocess,
                "run",
                side_effect=_fake_appimagetool,
                autospec=True,
            ):
                res = unix_installers.build_linux_appimage(
                    staging_dir=stage,
                    output_dir=out_dir,
                    version="2.1.0",
                    wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
                    python_version="3.13",
                    stamp_id="s1",
                    icon_png=icon_png,
                    appimagetool_bin="/usr/local/bin/appimagetool",
                    update_info="gh-releases-zsync|cpuguy96|StepCOVNet|stable|StepCOVNet-x86_64.AppImage.zsync",
                )
                self.assertEqual(
                    res.artifact_path.name, "StepCOVNet-2.1.0-x86_64.AppImage"
                )
                self.assertTrue(bool(res.artifact_path.stat().st_mode & stat.S_IXUSR))
                self.assertEqual(observed_env, [("1", "x86_64")])

                # --bundle-runtime invokes stage_bundled_python_runtime cleanly.
                with mock.patch.object(
                    unix_installers.linux_appimage_runtime,
                    "stage_bundled_python_runtime",
                    return_value=stage / "usr" / "python",
                    autospec=True,
                ) as m_stage:
                    res_bundled = unix_installers.build_linux_appimage(
                        staging_dir=stage,
                        output_dir=out_dir,
                        version="2.1.0",
                        wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
                        python_version="3.13",
                        stamp_id="s1",
                        appimagetool_bin="/usr/local/bin/appimagetool",
                        bundle_runtime=True,
                        prune_runtime=False,
                    )
                self.assertEqual(
                    res_bundled.artifact_path.name, "StepCOVNet-2.1.0-x86_64.AppImage"
                )
                m_stage.assert_called_once()
                self.assertFalse(m_stage.call_args.kwargs["prune"])

                # CLI main() path without icon_png or bin/uv.
                expect_appimage_licenses = False
                stage_min = tmp_p / "stage_lin_min"
                (stage_min / "app").mkdir(parents=True)
                stdout = io.StringIO()
                with (
                    mock.patch.object(
                        unix_installers.shutil,
                        "which",
                        return_value="/usr/local/bin/appimagetool",
                        autospec=True,
                    ),
                    contextlib.redirect_stdout(stdout),
                ):
                    rc = unix_installers.main(
                        [
                            "--platform",
                            "linux-x64",
                            "--staging-dir",
                            str(stage_min),
                            "--output-dir",
                            str(out_dir),
                            "--version",
                            "2.1.0",
                            "--wheel-filename",
                            "stepcovnet-2.1.0-py3-none-any.whl",
                            "--stamp-id",
                            "s1",
                        ]
                    )
                self.assertEqual(rc, 0)
                self.assertIn("StepCOVNet-2.1.0-x86_64.AppImage", stdout.getvalue())

                # bundle_runtime without staging bin/uv or PATH uv raises FileNotFoundError.
                with (
                    mock.patch.object(
                        unix_installers.shutil,
                        "which",
                        return_value=None,
                        autospec=True,
                    ),
                    self.assertRaisesRegex(FileNotFoundError, "uv binary not found"),
                ):
                    unix_installers.build_linux_appimage(
                        staging_dir=stage_min,
                        output_dir=out_dir,
                        version="2.1.0",
                        wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
                        python_version="3.13",
                        stamp_id="s1",
                        appimagetool_bin="/usr/local/bin/appimagetool",
                        bundle_runtime=True,
                    )

            with self.assertRaises(FileNotFoundError):
                unix_installers.build_linux_appimage(
                    staging_dir=tmp_p / "missing",
                    output_dir=out_dir,
                    version="2.1.0",
                    wheel_filename="w.whl",
                    python_version="3.13",
                    stamp_id="s1",
                    appimagetool_bin="/usr/local/bin/appimagetool",
                )

            with self.assertRaises(FileNotFoundError):
                unix_installers.build_linux_appimage(
                    staging_dir=stage,
                    output_dir=out_dir,
                    version="2.1.0",
                    wheel_filename="w.whl",
                    python_version="3.13",
                    stamp_id="s1",
                    icon_png=tmp_p / "missing.png",
                    appimagetool_bin="/usr/local/bin/appimagetool",
                )

            with (
                mock.patch.object(
                    unix_installers.shutil, "which", return_value=None, autospec=True
                ),
                self.assertRaisesRegex(FileNotFoundError, "appimagetool"),
            ):
                unix_installers.build_linux_appimage(
                    staging_dir=stage,
                    output_dir=out_dir,
                    version="2.1.0",
                    wheel_filename="w.whl",
                    python_version="3.13",
                    stamp_id="s1",
                )

            with (
                mock.patch.object(
                    unix_installers.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        args=[], returncode=1, stdout="", stderr="err"
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "appimagetool failed"),
            ):
                unix_installers.build_linux_appimage(
                    staging_dir=stage,
                    output_dir=out_dir,
                    version="2.1.0",
                    wheel_filename="w.whl",
                    python_version="3.13",
                    stamp_id="s1",
                    appimagetool_bin="/usr/local/bin/appimagetool",
                )

            def _bad_elf(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                pathlib.Path(cmd[-1]).write_bytes(b"NOT_ELF")
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="", stderr=""
                )

            with (
                mock.patch.object(
                    unix_installers.subprocess,
                    "run",
                    side_effect=_bad_elf,
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "ELF AppImage"),
            ):
                unix_installers.build_linux_appimage(
                    staging_dir=stage,
                    output_dir=out_dir,
                    version="2.1.0",
                    wheel_filename="w.whl",
                    python_version="3.13",
                    stamp_id="s1",
                    appimagetool_bin="/usr/local/bin/appimagetool",
                )

            proc = subprocess.run(
                [sys.executable, "-m", "tools.release.unix_installers", "--help"],
                capture_output=True,
                text=True,
                timeout=30.0,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("--platform", proc.stdout)
            self.assertIn("--zsync-file-url", proc.stdout)

    def test_release_workflow_appstream_validation_is_offline(self) -> None:
        workflow_path = (
            pathlib.Path(__file__).resolve().parents[3]
            / ".github"
            / "workflows"
            / "release-desktop.yml"
        )
        text = workflow_path.read_text(encoding="utf-8")
        appstream_lines = [
            line.strip()
            for line in text.splitlines()
            if "appstreamcli validate-tree" in line
        ]
        self.assertTrue(
            appstream_lines, "Expected appstreamcli validate-tree in workflow"
        )
        for line in appstream_lines:
            self.assertIn(
                "--no-net",
                line,
                f"CI appstreamcli validate-tree must pass --no-net to avoid CDN 403 flakes: {line}",
            )

    def test_nightly_channel_brands_macos_linux_and_release_workflow(self) -> None:
        plist = unix_installers.render_macos_info_plist(
            version="2.2.1", has_icon=True, channel="nightly"
        )
        self.assertIn("<string>StepCOVNet Nightly</string>", plist)
        self.assertIn("<string>net.stepcov.desktop.nightly</string>", plist)

        mac_launcher = unix_installers.render_macos_app_launcher(
            wheel_filename="stepcovnet-2.2.1-py3-none-any.whl",
            python_version="3.13",
            stamp_id="2.2.1_py3.13_abc_def",
            channel="nightly",
        )
        self.assertIn("Library/Application Support/StepCOVNet Nightly", mac_launcher)
        self.assertIn('export STEPCOVNET_BUNDLE_ROOT="$BUNDLE_DIR"', mac_launcher)
        self.assertIn('echo "Updating StepCOVNet Nightly"', mac_launcher)
        self.assertIn('echo "StepCOVNet Nightly Setup"', mac_launcher)

        desktop_entry = unix_installers.render_linux_desktop_entry(
            version="2.2.1", channel="nightly"
        )
        self.assertIn("Name=StepCOVNet Nightly", desktop_entry)

        apprun = unix_installers.render_linux_apprun(
            wheel_filename="stepcovnet-2.2.1-py3-none-any.whl",
            python_version="3.13",
            stamp_id="2.2.1_py3.13_abc_def",
            channel="nightly",
        )
        self.assertIn("}/StepCOVNet Nightly}", apprun)
        self.assertIn('echo "Updating StepCOVNet Nightly"', apprun)
        self.assertIn('--title="StepCOVNet Nightly Setup"', apprun)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            stage = tmp_p / "stage"
            stage.mkdir()
            (stage / "app").mkdir()
            for lic in (
                "LICENSE",
                "NOTICE",
                "LICENSE-WEIGHTS",
                "THIRD_PARTY_LICENSES.md",
            ):
                (stage / lic).write_text("lic\n", encoding="utf-8")

            seen_dmg_vols: list[str] = []
            seen_dmg_bundles: list[bool] = []

            def _fake_dmg(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                seen_dmg_vols.append(cmd[cmd.index("-V") + 1])
                dmg_root = pathlib.Path(cmd[-1])
                seen_dmg_bundles.append((dmg_root / "StepCOVNet Nightly.app").is_dir())
                out_dmg = pathlib.Path(cmd[cmd.index("-o") + 1])
                out_dmg.write_bytes(b"FAKE_DMG_DATA")
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="", stderr=""
                )

            with mock.patch.object(
                unix_installers.subprocess,
                "run",
                side_effect=_fake_dmg,
                autospec=True,
            ):
                unix_installers.build_macos_dmg(
                    staging_dir=stage,
                    output_dir=tmp_p / "mac_out",
                    version="2.2.1",
                    wheel_filename="stepcovnet-2.2.1-py3-none-any.whl",
                    python_version="3.13",
                    stamp_id="2.2.1_py3.13_abc_def",
                    dmg_tool_bin="/usr/bin/xorriso",
                    channel="nightly",
                )
            self.assertEqual(seen_dmg_vols, ["StepCOVNet Nightly"])
            self.assertEqual(seen_dmg_bundles, [True])

            seen_appdata: list[str] = []

            def _fake_appimage(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                appdir = pathlib.Path(cmd[-2])
                appdata = (
                    appdir
                    / "usr"
                    / "share"
                    / "metainfo"
                    / "net.stepcov.desktop.nightly.appdata.xml"
                )
                seen_appdata.append(appdata.read_text(encoding="utf-8"))
                pathlib.Path(cmd[-1]).write_bytes(b"\x7fELF" + b"\x00" * 64)
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="", stderr=""
                )

            with mock.patch.object(
                unix_installers.subprocess,
                "run",
                side_effect=_fake_appimage,
                autospec=True,
            ):
                unix_installers.build_linux_appimage(
                    staging_dir=stage,
                    output_dir=tmp_p / "lin_out",
                    version="2.2.1",
                    wheel_filename="stepcovnet-2.2.1-py3-none-any.whl",
                    python_version="3.13",
                    stamp_id="2.2.1_py3.13_abc_def",
                    appimagetool_bin="/usr/local/bin/appimagetool",
                    channel="nightly",
                )
            self.assertEqual(len(seen_appdata), 1)
            self.assertIn("<id>net.stepcov.desktop.nightly</id>", seen_appdata[0])
            self.assertIn("<name>StepCOVNet Nightly</name>", seen_appdata[0])

        workflow_path = (
            pathlib.Path(__file__).resolve().parents[3]
            / ".github"
            / "workflows"
            / "release-desktop.yml"
        )
        wf_text = workflow_path.read_text(encoding="utf-8")
        self.assertIn('--release-channel "$RELEASE_CHANNEL"', wf_text)
        self.assertIn('--channel "$win_channel"', wf_text)
        self.assertIn('--channel "$mac_channel"', wf_text)
        self.assertIn('--channel "$lin_channel"', wf_text)
        self.assertIn('$pkgName = "$pkgName.Nightly"', wf_text)
        self.assertIn('$displayName = "$displayName Nightly"', wf_text)
        self.assertIn('app_bundle="StepCOVNet Nightly.app"', wf_text)
