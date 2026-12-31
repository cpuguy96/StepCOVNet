from __future__ import annotations

import hashlib
import io
import pathlib
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from tests.tools.release.windows_signing_test import make_synthetic_pe
from tools.release import license_compliance, portable_templates, windows_installer


def _extract_outfile(nsi_text: str) -> pathlib.Path:
    match = re.search(r'^OutFile\s+"([^"]+)"$', nsi_text, flags=re.MULTILINE)
    assert match is not None, f"OutFile directive missing from NSI:\n{nsi_text}"
    return pathlib.Path(match.group(1))


class WindowsInstallerTemplatesTest(unittest.TestCase):
    def test_normalize_win32_version_and_template_rendering(self) -> None:
        self.assertEqual(windows_installer.normalize_win32_version("2.1.0"), "2.1.0.0")
        self.assertEqual(
            windows_installer.normalize_win32_version("2.1.3rc4"), "2.1.3.4"
        )
        self.assertEqual(windows_installer.normalize_win32_version("3"), "3.0.0.0")

        out_launcher = pathlib.Path("/tmp/payload/StepCOVNet.exe")
        ico = pathlib.Path("/tmp/resources/icon.ico")
        launcher_nsi = windows_installer.render_windows_exe_launcher_nsi(
            version="2.1.0",
            stamp_id="2.1.0_py3.13_abc_def",
            output_exe=out_launcher,
            icon_path=ico,
        )
        self.assertIn("Unicode true", launcher_nsi)
        self.assertIn("SilentInstall silent", launcher_nsi)
        self.assertIn("RequestExecutionLevel user", launcher_nsi)
        self.assertIn('Icon "/tmp/resources/icon.ico"', launcher_nsi)
        self.assertIn(
            '!define EXPECTED_STAMP_PREFIX "2.1.0_py3.13_abc_def_"', launcher_nsi
        )
        self.assertIn(".venv\\.stepcovnet-stamp", launcher_nsi)
        self.assertIn('--app-root "$EXEDIR\\."', launcher_nsi)
        self.assertIn(
            f'VIAddVersionKey "LegalCopyright" "{license_compliance.LEGAL_COPYRIGHT}"',
            launcher_nsi,
        )
        self.assertNotIn("stepcovnet-desktop-gui.exe", launcher_nsi)
        self.assertNotIn("pythonw.exe", launcher_nsi)
        self.assertIn(".venv\\Scripts\\python.exe", launcher_nsi)
        self.assertIn("--gpu", launcher_nsi)
        self.assertIn("run_bootstrap_cpu", launcher_nsi)
        self.assertIn("run_bootstrap_gpu", launcher_nsi)
        self.assertIn("run_bootstrap_reinstall", launcher_nsi)
        self.assertIn('StrCpy $2 " -Gpu"', launcher_nsi)
        self.assertIn('StrCpy $2 " -Cpu"', launcher_nsi)
        self.assertIn('StrCpy $2 " -Reinstall"', launcher_nsi)
        self.assertIn(
            "Sysnative\\WindowsPowerShell\\v1.0\\powershell.exe", launcher_nsi
        )
        self.assertIn('!define CREATE_NO_WINDOW "0x08000000"', launcher_nsi)
        self.assertIn("kernel32::CreateProcessW(w r8, w r9,", launcher_nsi)
        self.assertIn("kernel32::CloseHandle(", launcher_nsi)
        self.assertIn("System::Free $5", launcher_nsi)
        self.assertIn("System::Free $6", launcher_nsi)
        self.assertNotIn('Exec \'"$EXEDIR\\.venv\\Scripts\\pythonw.exe"', launcher_nsi)
        self.assertIn("first_run_setup.ps1", launcher_nsi)
        self.assertIn("-WindowStyle Hidden", launcher_nsi)
        self.assertIn("GetParameters", launcher_nsi)
        self.assertIn("--console", launcher_nsi)
        self.assertIn("--check", launcher_nsi)
        self.assertIn("--no-gui", launcher_nsi)
        self.assertIn("Launch StepCOVNet.bat", launcher_nsi)
        # Ensure STARTUPINFOW uses dwFlags=0 (no STARTF_USESHOWWINDOW/SW_HIDE) so
        # CREATE_NO_WINDOW suppresses consoles without hiding GUI windows.
        self.assertIn(
            "*(i 68, p 0, p 0, p 0, i 0, i 0, i 0, i 0, i 0, i 0, i 0, i 0, i 0, p 0, p 0, p 0, p 0)",
            launcher_nsi,
        )
        self.assertNotIn("i 1, i 0, p 0, p 0, p 0, p 0", launcher_nsi)
        # Ensure working dir uses register ref r3 (safe for apostrophes in $EXEDIR).
        self.assertIn("w r3, p r5, p r6", launcher_nsi)

        # Cross-module stamp contract: .bat writer and .exe reader use identical file & prefix.
        bat_text = portable_templates.render_windows_launcher(
            wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
            python_version="3.13",
            stamp_id="2.1.0_py3.13_abc_def",
            uv_version="0.11.26",
            default_preset="fast",
        )
        self.assertIn(".venv\\.stepcovnet-stamp", bat_text)
        self.assertIn("2.1.0_py3.13_abc_def_%TORCH_BACKEND%", bat_text)

        # Verify NSIS string escaping for special characters.
        escaped_nsi = windows_installer.render_windows_exe_launcher_nsi(
            version="2.1.0",
            stamp_id="2.1.0_py3.13_abc_def",
            output_exe=pathlib.Path('/tmp/$cost/"out"/StepCOVNet.exe'),
            icon_path=None,
        )
        self.assertIn('OutFile "/tmp/$$cost/$\\"out$\\"/StepCOVNet.exe"', escaped_nsi)

        launcher_no_ico = windows_installer.render_windows_exe_launcher_nsi(
            version="2.1.0",
            stamp_id="2.1.0_py3.13_abc_def",
            output_exe=out_launcher,
            icon_path=None,
        )
        self.assertNotIn("Icon ", launcher_no_ico)

        msix_nsi = windows_installer.render_windows_exe_launcher_nsi(
            version="2.1.0",
            stamp_id="2.1.0_py3.13_abc_def",
            output_exe=out_launcher,
            icon_path=ico,
            msix_mode=True,
        )
        self.assertIn('CreateDirectory "$LOCALAPPDATA\\StepCOVNet"', msix_nsi)
        self.assertIn('STEPCOVNET_BUNDLE_ROOT", w "$EXEDIR"', msix_nsi)
        self.assertIn('STEPCOVNET_APP_ROOT", w "$LOCALAPPDATA\\StepCOVNet"', msix_nsi)
        self.assertIn(
            'IfFileExists "$LOCALAPPDATA\\StepCOVNet\\.venv\\Scripts\\python.exe"',
            msix_nsi,
        )
        self.assertIn(
            '-AppRoot "$LOCALAPPDATA\\StepCOVNet\\." -BundleRoot "$EXEDIR\\."$2',
            msix_nsi,
        )
        self.assertIn('IfFileExists "$EXEDIR\\app\\first_run_setup.ps1"', msix_nsi)

        setup_nsi = windows_installer.render_windows_setup_nsi(
            version="2.1.0",
            source_dir=pathlib.Path("/tmp/payload"),
            output_exe=pathlib.Path("/tmp/dist/StepCOVNet-Setup-2.1.0-windows-x64.exe"),
            icon_path=ico,
        )
        self.assertIn('!include "MUI2.nsh"', setup_nsi)
        self.assertIn(
            f'VIAddVersionKey "LegalCopyright" "{license_compliance.LEGAL_COPYRIGHT}"',
            setup_nsi,
        )
        self.assertIn('InstallDir "$LOCALAPPDATA\\Programs\\StepCOVNet"', setup_nsi)
        self.assertIn("RequestExecutionLevel user", setup_nsi)
        self.assertIn("SetCompressor /SOLID lzma", setup_nsi)
        self.assertIn('!define MUI_ICON "/tmp/resources/icon.ico"', setup_nsi)
        self.assertIn(
            '!define MUI_FINISHPAGE_RUN "$INSTDIR\\StepCOVNet.exe"', setup_nsi
        )
        self.assertIn('CreateShortCut "$DESKTOP\\StepCOVNet.lnk"', setup_nsi)
        self.assertIn('Section "Uninstall"', setup_nsi)
        for lic_name in license_compliance.BUNDLED_LICENSE_FILES:
            self.assertIn(f'Delete "$INSTDIR\\{lic_name}"', setup_nsi)
        for managed_dir in (
            "app",
            "bin",
            "resources",
            "python",
            ".venv",
            "cache",
            "models",
        ):
            self.assertIn(f'RMDir /r "$INSTDIR\\{managed_dir}"', setup_nsi)

        setup_no_ico = windows_installer.render_windows_setup_nsi(
            version="2.1.0",
            source_dir=pathlib.Path("/tmp/payload"),
            output_exe=pathlib.Path("/tmp/dist/StepCOVNet-Setup-2.1.0-windows-x64.exe"),
            icon_path=None,
        )
        self.assertNotIn("MUI_ICON", setup_no_ico)


class BuildWindowsInstallerTest(unittest.TestCase):
    def test_build_windows_installer_success_and_cli_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            stage_dir = tmp_p / "staged"
            (stage_dir / "app").mkdir(parents=True)
            (stage_dir / "Launch StepCOVNet.bat").write_text(
                "@echo off\r\n", encoding="utf-8"
            )
            icon_file = tmp_p / "icon.ico"
            icon_file.write_bytes(b"\x00\x00\x01\x00")
            out_dir = tmp_p / "dist"
            seen_scripts: list[str] = []

            def _fake_makensis(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                nsi_path = pathlib.Path(cmd[-1])
                nsi_text = nsi_path.read_text(encoding="utf-8")
                seen_scripts.append(nsi_path.name)
                out_exe = _extract_outfile(nsi_text)
                out_exe.parent.mkdir(parents=True, exist_ok=True)
                out_exe.write_bytes(b"MZ" + nsi_path.name.encode("utf-8"))
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="ok", stderr=""
                )

            with mock.patch.object(
                windows_installer.subprocess,
                "run",
                side_effect=_fake_makensis,
                autospec=True,
            ):
                res = windows_installer.build_windows_installer(
                    staging_dir=stage_dir,
                    output_dir=out_dir,
                    version="2.1.0",
                    stamp_id="2.1.0_py3.13_abc_def",
                    icon_path=icon_file,
                    makensis_bin="/usr/bin/makensis",
                )

            self.assertEqual(seen_scripts, ["launcher.nsi", "setup.nsi"])
            self.assertEqual(
                res.installer_path.name, "StepCOVNet-Setup-2.1.0-windows-x64.exe"
            )
            self.assertTrue(res.installer_path.is_file())
            self.assertTrue(res.sha256_path.is_file())
            expected_sha = hashlib.sha256(res.installer_path.read_bytes()).hexdigest()
            self.assertEqual(res.installer_sha256, expected_sha)
            self.assertIn(expected_sha, res.sha256_path.read_text(encoding="utf-8"))
            # Original staging_dir is never mutated with compiled StepCOVNet.exe.
            self.assertFalse((stage_dir / "StepCOVNet.exe").exists())

            # Exercise CLI main() with --icon omitted and makensis resolved via PATH.
            stdout = io.StringIO()
            with (
                mock.patch.object(
                    windows_installer.shutil,
                    "which",
                    return_value="/usr/bin/makensis",
                    autospec=True,
                ),
                mock.patch.object(
                    windows_installer.subprocess,
                    "run",
                    side_effect=_fake_makensis,
                    autospec=True,
                ),
                mock.patch("sys.stdout", stdout),
            ):
                rc = windows_installer.main(
                    [
                        "--staging-dir",
                        str(stage_dir),
                        "--output-dir",
                        str(out_dir),
                        "--version",
                        "2.1.0",
                        "--stamp-id",
                        "2.1.0_py3.13_abc_def",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("StepCOVNet-Setup-2.1.0-windows-x64.exe", stdout.getvalue())

    def test_build_windows_installer_error_paths_and_module_help(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            stage_dir = tmp_p / "staged"
            stage_dir.mkdir()
            out_dir = tmp_p / "dist"

            with self.assertRaises(FileNotFoundError):
                windows_installer.build_windows_installer(
                    staging_dir=tmp_p / "missing_stage",
                    output_dir=out_dir,
                    version="2.1.0",
                    stamp_id="s1",
                    makensis_bin="/usr/bin/makensis",
                )

            with self.assertRaises(FileNotFoundError):
                windows_installer.build_windows_installer(
                    staging_dir=stage_dir,
                    output_dir=out_dir,
                    version="2.1.0",
                    stamp_id="s1",
                    icon_path=tmp_p / "missing.ico",
                    makensis_bin="/usr/bin/makensis",
                )

            with (
                mock.patch.object(
                    windows_installer.shutil, "which", return_value=None, autospec=True
                ),
                self.assertRaisesRegex(FileNotFoundError, "makensis"),
            ):
                windows_installer.build_windows_installer(
                    staging_dir=stage_dir,
                    output_dir=out_dir,
                    version="2.1.0",
                    stamp_id="s1",
                )

            # Non-zero makensis exit raises RuntimeError.
            with (
                mock.patch.object(
                    windows_installer.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        args=[], returncode=1, stdout="", stderr="syntax error"
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "makensis failed"),
            ):
                windows_installer.build_windows_installer(
                    staging_dir=stage_dir,
                    output_dir=out_dir,
                    version="2.1.0",
                    stamp_id="s1",
                    makensis_bin="/usr/bin/makensis",
                )

            # Corrupt launcher binary (missing MZ header) fails loudly.
            def _bad_launcher(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                out_exe = _extract_outfile(
                    pathlib.Path(cmd[-1]).read_text(encoding="utf-8")
                )
                out_exe.parent.mkdir(parents=True, exist_ok=True)
                out_exe.write_bytes(b"NOT_PE")
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="", stderr=""
                )

            with (
                mock.patch.object(
                    windows_installer.subprocess,
                    "run",
                    side_effect=_bad_launcher,
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "PE launcher"),
            ):
                windows_installer.build_windows_installer(
                    staging_dir=stage_dir,
                    output_dir=out_dir,
                    version="2.1.0",
                    stamp_id="s1",
                    makensis_bin="/usr/bin/makensis",
                )

            # Valid launcher + corrupt setup binary fails loudly.
            def _bad_setup(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                nsi_path = pathlib.Path(cmd[-1])
                out_exe = _extract_outfile(nsi_path.read_text(encoding="utf-8"))
                out_exe.parent.mkdir(parents=True, exist_ok=True)
                out_exe.write_bytes(
                    b"MZok" if nsi_path.name == "launcher.nsi" else b"BAD"
                )
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="", stderr=""
                )

            with (
                mock.patch.object(
                    windows_installer.subprocess,
                    "run",
                    side_effect=_bad_setup,
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "PE installer"),
            ):
                windows_installer.build_windows_installer(
                    staging_dir=stage_dir,
                    output_dir=out_dir,
                    version="2.1.0",
                    stamp_id="s1",
                    makensis_bin="/usr/bin/makensis",
                )

            proc = subprocess.run(
                [sys.executable, "-m", "tools.release.windows_installer", "--help"],
                capture_output=True,
                text=True,
                timeout=30.0,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("--staging-dir", proc.stdout)
            self.assertIn("--sign-cert", proc.stdout)

    def test_sign_windows_executable_and_signed_installer_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            exe = tmp_p / "StepCOVNet.exe"
            exe.write_bytes(b"MZunsigned")
            cert = tmp_p / "cert.pfx"
            cert.write_bytes(b"FAKE-PFX")

            # Missing exe, cert, bad URLs, and missing tool fail cleanly.
            with self.assertRaises(FileNotFoundError):
                windows_installer.sign_windows_executable(
                    tmp_p / "missing.exe", cert_path=cert, cert_password="pw"
                )
            with self.assertRaises(FileNotFoundError):
                windows_installer.sign_windows_executable(
                    exe, cert_path=tmp_p / "missing.pfx", cert_password="pw"
                )
            with self.assertRaisesRegex(ValueError, "timestamp_url"):
                windows_installer.sign_windows_executable(
                    exe,
                    cert_path=cert,
                    cert_password="pw",
                    timestamp_url="http://insecure.example",
                    sign_tool_bin="/usr/bin/osslsigncode",
                )
            with (
                mock.patch.object(
                    windows_installer.shutil, "which", return_value=None, autospec=True
                ),
                self.assertRaisesRegex(FileNotFoundError, "osslsigncode"),
            ):
                windows_installer.sign_windows_executable(
                    exe, cert_path=cert, cert_password="pw"
                )

            # osslsigncode happy path uses -readpass file (never raw password in argv).
            seen_cmds: list[list[str]] = []

            def _fake_ossl(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(list(cmd))
                out_idx = cmd.index("-out") + 1
                pass_idx = cmd.index("-readpass") + 1
                pass_path = pathlib.Path(cmd[pass_idx])
                self.assertEqual(pass_path.read_text(encoding="utf-8"), "s3cr3t")
                self.assertEqual(stat.S_IMODE(pass_path.stat().st_mode), 0o600)
                self.assertNotIn("s3cr3t", cmd)
                pathlib.Path(cmd[out_idx]).write_bytes(b"MZsigned-ossl")
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="ok", stderr=""
                )

            with mock.patch.object(
                windows_installer.subprocess,
                "run",
                side_effect=_fake_ossl,
                autospec=True,
            ):
                windows_installer.sign_windows_executable(
                    exe,
                    cert_path=cert,
                    cert_password="s3cr3t",
                    sign_tool_bin="/usr/bin/osslsigncode",
                )
            self.assertEqual(exe.read_bytes(), b"MZsigned-ossl")

            # osslsigncode failure scrubs password from stdout/stderr and raises RuntimeError.
            with (
                mock.patch.object(
                    windows_installer.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        args=[],
                        returncode=1,
                        stdout="echo pw!",
                        stderr="bad cert pw!",
                    ),
                    autospec=True,
                ),
                self.assertRaises(RuntimeError) as ossl_err,
            ):
                windows_installer.sign_windows_executable(
                    exe,
                    cert_path=cert,
                    cert_password="pw!",
                    sign_tool_bin="/usr/bin/osslsigncode",
                )
            self.assertIn("osslsigncode failed", str(ossl_err.exception))
            self.assertNotIn("pw!", str(ossl_err.exception))
            self.assertIn("***", str(ossl_err.exception))

            def _bad_ossl_out(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                pathlib.Path(cmd[cmd.index("-out") + 1]).write_bytes(b"NOPE")
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="", stderr=""
                )

            with (
                mock.patch.object(
                    windows_installer.subprocess,
                    "run",
                    side_effect=_bad_ossl_out,
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "signed Win32 PE"),
            ):
                windows_installer.sign_windows_executable(
                    exe,
                    cert_path=cert,
                    cert_password="pw",
                    sign_tool_bin="/usr/bin/osslsigncode",
                )

            # signtool happy path (with password and with empty password omitting /p).
            with mock.patch.object(
                windows_installer.subprocess,
                "run",
                return_value=subprocess.CompletedProcess(
                    args=[], returncode=0, stdout="signed", stderr=""
                ),
                autospec=True,
            ) as m_st:
                windows_installer.sign_windows_executable(
                    exe,
                    cert_path=cert,
                    cert_password="pw!",
                    sign_tool_bin="C:/WindowsKits/signtool.exe",
                )
                self.assertIn("/fd", m_st.call_args.args[0])
                self.assertIn("/p", m_st.call_args.args[0])
                windows_installer.sign_windows_executable(
                    exe,
                    cert_path=cert,
                    cert_password="",
                    sign_tool_bin="C:/WindowsKits/signtool.exe",
                )
                self.assertNotIn("/p", m_st.call_args.args[0])

            with (
                mock.patch.object(
                    windows_installer.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        args=[], returncode=1, stdout="", stderr="failed with pw!"
                    ),
                    autospec=True,
                ),
                self.assertRaises(RuntimeError) as ctx,
            ):
                windows_installer.sign_windows_executable(
                    exe,
                    cert_path=cert,
                    cert_password="pw!",
                    sign_tool_bin="signtool.exe",
                )
            self.assertNotIn("pw!", str(ctx.exception))
            self.assertIn("***", str(ctx.exception))

            # signtool corrupt PE post-check fails loudly.
            bad_pe = tmp_p / "Corrupt.exe"
            bad_pe.write_bytes(b"NOPE")
            with (
                mock.patch.object(
                    windows_installer.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        args=[], returncode=0, stdout="ok", stderr=""
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "signed Win32 PE"),
            ):
                windows_installer.sign_windows_executable(
                    bad_pe,
                    cert_path=cert,
                    cert_password="pw!",
                    sign_tool_bin="signtool.exe",
                )

            # build_windows_installer signs BOTH StepCOVNet.exe and setup .exe.
            stage_dir = tmp_p / "staged"
            stage_dir.mkdir()
            out_dir = tmp_p / "dist"
            signed_targets: list[str] = []

            def _fake_makensis_and_sign(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                if cmd[0] == "/usr/bin/makensis":
                    nsi_path = pathlib.Path(cmd[-1])
                    out_exe = _extract_outfile(nsi_path.read_text(encoding="utf-8"))
                    out_exe.parent.mkdir(parents=True, exist_ok=True)
                    out_exe.write_bytes(b"MZ" + nsi_path.name.encode("utf-8"))
                else:
                    in_exe = pathlib.Path(cmd[cmd.index("-in") + 1])
                    signed_targets.append(in_exe.name)
                    pathlib.Path(cmd[cmd.index("-out") + 1]).write_bytes(b"MZsigned")
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="ok", stderr=""
                )

            with mock.patch.object(
                windows_installer.subprocess,
                "run",
                side_effect=_fake_makensis_and_sign,
                autospec=True,
            ):
                res = windows_installer.build_windows_installer(
                    staging_dir=stage_dir,
                    output_dir=out_dir,
                    version="2.1.0",
                    stamp_id="2.1.0_py3.13_abc_def",
                    makensis_bin="/usr/bin/makensis",
                    sign_cert_path=cert,
                    sign_cert_password="s3cr3t",
                    sign_tool_bin="/usr/bin/osslsigncode",
                )
            self.assertEqual(
                signed_targets,
                ["StepCOVNet.exe", "StepCOVNet-Setup-2.1.0-windows-x64.exe"],
            )
            self.assertEqual(res.installer_path.read_bytes(), b"MZsigned")

    def test_two_stage_launcher_prebuilt_installer_and_rehash_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            # build_windows_launcher error paths (missing icon / missing makensis).
            with self.assertRaises(FileNotFoundError):
                windows_installer.build_windows_launcher(
                    output_dir=tmp_p / "out_l",
                    version="2.1.0",
                    stamp_id="s1",
                    icon_path=tmp_p / "missing.ico",
                    makensis_bin="/usr/bin/makensis",
                )
            with (
                mock.patch.object(
                    windows_installer.shutil, "which", return_value=None, autospec=True
                ),
                self.assertRaisesRegex(FileNotFoundError, "makensis"),
            ):
                windows_installer.build_windows_launcher(
                    output_dir=tmp_p / "out_l", version="2.1.0", stamp_id="s1"
                )

            # Two-stage CLI flow: --launcher-only -> external sign -> --prebuilt-launcher -> --rehash-installer.
            stage_dir = tmp_p / "staged"
            stage_dir.mkdir()
            out_dir = tmp_p / "dist"
            seen_nsi: list[str] = []
            seen_payload_launcher: list[bytes] = []

            def _fake_two_stage(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                nsi_path = pathlib.Path(cmd[-1])
                nsi_text = nsi_path.read_text(encoding="utf-8")
                seen_nsi.append(nsi_path.name)
                if nsi_path.name == "setup.nsi":
                    packed_launcher = nsi_path.parent / "payload" / "StepCOVNet.exe"
                    seen_payload_launcher.append(packed_launcher.read_bytes())
                out_exe = _extract_outfile(nsi_text)
                out_exe.parent.mkdir(parents=True, exist_ok=True)
                out_exe.write_bytes(make_synthetic_pe(pe_magic=0x10B, signed=True))
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="ok", stderr=""
                )

            stdout = io.StringIO()
            with (
                mock.patch.object(
                    windows_installer.subprocess,
                    "run",
                    side_effect=_fake_two_stage,
                    autospec=True,
                ),
                mock.patch("sys.stdout", stdout),
            ):
                rc1 = windows_installer.main(
                    [
                        "--launcher-only",
                        "--output-dir",
                        str(tmp_p / "launcher_out"),
                        "--version",
                        "2.1.0",
                        "--stamp-id",
                        "2.1.0_py3.13_abc_def",
                        "--makensis",
                        "/usr/bin/makensis",
                    ]
                )
                self.assertEqual(rc1, 0)
                rc1_msix = windows_installer.main(
                    [
                        "--launcher-only",
                        "--msix-mode",
                        "--output-dir",
                        str(tmp_p / "msix_launcher_out"),
                        "--version",
                        "2.1.0",
                        "--stamp-id",
                        "2.1.0_py3.13_abc_def",
                        "--makensis",
                        "/usr/bin/makensis",
                    ]
                )
                self.assertEqual(rc1_msix, 0)
                self.assertTrue(
                    (tmp_p / "msix_launcher_out" / "StepCOVNet.exe").is_file()
                )
                launcher_bin = tmp_p / "launcher_out" / "StepCOVNet.exe"
                self.assertTrue(launcher_bin.is_file())
                signed_launcher_bytes = make_synthetic_pe(pe_magic=0x10B, signed=True)
                launcher_bin.write_bytes(signed_launcher_bytes)

                rc2 = windows_installer.main(
                    [
                        "--staging-dir",
                        str(stage_dir),
                        "--output-dir",
                        str(out_dir),
                        "--prebuilt-launcher",
                        str(launcher_bin),
                        "--version",
                        "2.1.0",
                        "--stamp-id",
                        "2.1.0_py3.13_abc_def",
                        "--makensis",
                        "/usr/bin/makensis",
                    ]
                )
                self.assertEqual(rc2, 0)
                setup_exe = out_dir / "StepCOVNet-Setup-2.1.0-windows-x64.exe"
                rc3 = windows_installer.main(
                    ["--rehash-installer", str(setup_exe), "--require-signed"]
                )
                self.assertEqual(rc3, 0)

            self.assertEqual(seen_nsi, ["launcher.nsi", "launcher.nsi", "setup.nsi"])
            self.assertEqual(seen_payload_launcher, [signed_launcher_bytes])
            self.assertIn(
                "Verified StepCOVNet-Setup-2.1.0-windows-x64.exe", stdout.getvalue()
            )

            # prebuilt_launcher_exe validation error paths + CLI parser errors.
            with self.assertRaises(FileNotFoundError):
                windows_installer.build_windows_installer(
                    staging_dir=stage_dir,
                    output_dir=out_dir,
                    version="2.1.0",
                    stamp_id="s1",
                    makensis_bin="/usr/bin/makensis",
                    prebuilt_launcher_exe=tmp_p / "missing_launcher.exe",
                )
            bad_prebuilt = tmp_p / "bad_launcher.exe"
            bad_prebuilt.write_bytes(b"NOPE")
            with self.assertRaisesRegex(RuntimeError, "Win32 PE launcher"):
                windows_installer.build_windows_installer(
                    staging_dir=stage_dir,
                    output_dir=out_dir,
                    version="2.1.0",
                    stamp_id="s1",
                    makensis_bin="/usr/bin/makensis",
                    prebuilt_launcher_exe=bad_prebuilt,
                )
            with (
                mock.patch("sys.stderr", io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                windows_installer.main(["--launcher-only"])
            with (
                mock.patch("sys.stderr", io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                windows_installer.main(
                    [
                        "--output-dir",
                        str(out_dir),
                        "--version",
                        "2.1.0",
                        "--stamp-id",
                        "s1",
                    ]
                )

    def test_nightly_channel_brands_launcher_setup_shortcuts_and_msix_data_root(
        self,
    ) -> None:
        out_launcher = pathlib.Path("/tmp/payload/StepCOVNet.exe")
        launcher_nsi = windows_installer.render_windows_exe_launcher_nsi(
            version="2.2.1",
            stamp_id="2.2.1_py3.13_abc_def",
            output_exe=out_launcher,
            channel="nightly",
        )
        self.assertIn('Name "StepCOVNet Nightly"', launcher_nsi)
        self.assertIn(
            'VIAddVersionKey "ProductName" "StepCOVNet Nightly"', launcher_nsi
        )
        self.assertIn(
            'VIAddVersionKey "FileDescription" "StepCOVNet Nightly Desktop Launcher"',
            launcher_nsi,
        )

        msix_nightly = windows_installer.render_windows_exe_launcher_nsi(
            version="2.2.1",
            stamp_id="2.2.1_py3.13_abc_def",
            output_exe=out_launcher,
            msix_mode=True,
            channel="nightly",
        )
        self.assertIn(
            'CreateDirectory "$LOCALAPPDATA\\StepCOVNet Nightly"', msix_nightly
        )
        self.assertIn(
            'SetEnvironmentVariableW(w "STEPCOVNET_APP_ROOT", w "$LOCALAPPDATA\\StepCOVNet Nightly")',
            msix_nightly,
        )

        setup_nsi = windows_installer.render_windows_setup_nsi(
            version="2.2.1",
            source_dir=pathlib.Path("/tmp/stage"),
            output_exe=pathlib.Path("/tmp/StepCOVNet-Setup-2.2.1-windows-x64.exe"),
            channel="nightly",
        )
        self.assertIn('!define APP_NAME "StepCOVNet Nightly"', setup_nsi)
        self.assertIn(
            '!define UNINST_KEY "Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\StepCOVNet Nightly"',
            setup_nsi,
        )
        self.assertIn(
            'InstallDir "$LOCALAPPDATA\\Programs\\StepCOVNet Nightly"', setup_nsi
        )
        self.assertIn(
            '!define MUI_WELCOMEPAGE_TITLE "StepCOVNet Nightly Setup"', setup_nsi
        )
        self.assertIn(
            '!define MUI_FINISHPAGE_RUN_TEXT "Launch StepCOVNet Nightly"', setup_nsi
        )
        self.assertIn(
            'CreateShortCut "$SMPROGRAMS\\StepCOVNet Nightly\\StepCOVNet Nightly.lnk"',
            setup_nsi,
        )
        self.assertIn(
            'CreateShortCut "$DESKTOP\\StepCOVNet Nightly.lnk"',
            setup_nsi,
        )
        self.assertIn('Delete "$DESKTOP\\StepCOVNet Nightly.lnk"', setup_nsi)
        self.assertIn('RMDir "$SMPROGRAMS\\StepCOVNet Nightly"', setup_nsi)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            stage_dir = tmp_p / "stage"
            stage_dir.mkdir()
            out_dir = tmp_p / "out"
            captured_nsi: list[str] = []

            def _fake_makensis(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                nsi_text = pathlib.Path(cmd[-1]).read_text(encoding="utf-8")
                captured_nsi.append(nsi_text)
                out_file = _extract_outfile(nsi_text)
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_bytes(make_synthetic_pe())
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="ok", stderr=""
                )

            with (
                mock.patch.object(
                    windows_installer.subprocess,
                    "run",
                    side_effect=_fake_makensis,
                    autospec=True,
                ),
                mock.patch("sys.stdout", io.StringIO()),
            ):
                rc = windows_installer.main(
                    [
                        "--staging-dir",
                        str(stage_dir),
                        "--output-dir",
                        str(out_dir),
                        "--version",
                        "2.2.1",
                        "--stamp-id",
                        "s_nightly",
                        "--channel",
                        "nightly",
                        "--makensis",
                        "/usr/bin/makensis",
                    ]
                )
                rc_msix = windows_installer.main(
                    [
                        "--launcher-only",
                        "--msix-mode",
                        "--output-dir",
                        str(tmp_p / "msix_out"),
                        "--version",
                        "2.2.1",
                        "--stamp-id",
                        "s_nightly",
                        "--channel",
                        "nightly",
                        "--makensis",
                        "/usr/bin/makensis",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(rc_msix, 0)
            self.assertEqual(len(captured_nsi), 3)
            self.assertIn('Name "StepCOVNet Nightly"', captured_nsi[0])
            self.assertIn('!define APP_NAME "StepCOVNet Nightly"', captured_nsi[1])
            self.assertIn("$LOCALAPPDATA\\StepCOVNet Nightly", captured_nsi[2])
