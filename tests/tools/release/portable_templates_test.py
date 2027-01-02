from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

import pytest

from tools.release import (
    portable_templates,
    portable_templates_common,
    portable_templates_posix,
    portable_templates_windows,
    portable_templates_windows_gui_ui,
    portable_templates_windows_gui_worker,
)


class PortableTemplatesTest(unittest.TestCase):
    def test_windows_launchers_safe_control_flow_and_ps_quoting(self) -> None:
        sha = "a" * 64
        files = portable_templates.build_platform_launchers(
            platform_id="windows-x64",
            version="2.1.0",
            wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
            python_version="3.13",
            stamp_id="2.1.0_py3.13_abc123_def456",
            uv_version="0.11.26",
            default_preset="fast",
            uv_archive_sha256=sha,
        )
        by_name = {item.rel_path: item for item in files}
        self.assertEqual(
            set(by_name),
            {
                "Launch StepCOVNet.bat",
                "StepCOVNet CLI.bat",
                "app/first_run_setup.ps1",
                "README-PORTABLE.txt",
            },
        )
        launcher = by_name["Launch StepCOVNet.bat"]
        self.assertTrue(launcher.crlf)
        self.assertFalse(launcher.executable)
        self.assertIn(
            'set "EXPECTED_STAMP=2.1.0_py3.13_abc123_def456_%TORCH_BACKEND%"',
            launcher.content,
        )
        # Ensure flat goto control flow (no parse-time %CURRENT_STAMP% / %RC% bugs).
        self.assertIn(
            'if not "%NEED_SETUP%"=="0" goto after_stamp_check', launcher.content
        )
        self.assertIn('if not "%CONSOLE_MODE%"=="1" goto launch_gui', launcher.content)
        # Preserve drive roots like E:\ and avoid single-quoting %APP_ROOT% in PowerShell.
        self.assertIn('if not "%APP_ROOT:~3%"==""', launcher.content)
        self.assertIn("$env:APP_ROOT_NORM", launcher.content)
        self.assertNotIn("'%APP_ROOT%", launcher.content)
        self.assertIn(f"if($h -ne '{sha}')", launcher.content)
        self.assertIn(
            'if "%TORCH_BACKEND%"=="" set "TORCH_BACKEND=online"', launcher.content
        )
        self.assertIn('if /I "%~1"=="--offline"', launcher.content)
        self.assertIn("requirements-desktop-online.txt", launcher.content)
        self.assertIn(
            'if "%OLD_BACKEND%"=="" if /I "%CURRENT_STAMP:~0,27%"=="2.1.0_py3.13_abc123_def456_" (',
            launcher.content,
        )
        self.assertIn('set "OLD_BACKEND=%CURRENT_STAMP:~27%"', launcher.content)
        self.assertIn(
            'if "%EXPLICIT_BACKEND%"=="0" if "%FORCE_REINSTALL%"=="0" if not "%OLD_BACKEND%"=="" set "TORCH_BACKEND=%OLD_BACKEND%"',
            launcher.content,
        )
        self.assertIn('set "EXPECTED_REQ=def456"', launcher.content)
        self.assertIn(":fast_wheel_update", launcher.content)
        self.assertIn(":fast_deps_update", launcher.content)
        self.assertIn('if /I "%~1"=="--gpu"', launcher.content)
        self.assertIn('set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"', launcher.content)
        self.assertIn('--torch-backend "%TORCH_BACKEND%"', launcher.content)
        self.assertIn("--no-deps --force-reinstall", launcher.content)
        self.assertIn('if exist "%BUNDLE_ROOT_NORM%\\StepCOVNet.exe"', launcher.content)
        self.assertIn('if exist "%APP_ROOT_NORM%\\StepCOVNet.exe"', launcher.content)
        self.assertIn(
            'copy /Y "%BUNDLE_ROOT_NORM%\\bin\\uv.exe" "%APP_ROOT_NORM%\\bin\\uv.exe"',
            launcher.content,
        )
        # MSIX WindowsApps blocks CreateProcess on bundled bin\uv.exe and StepCOVNet.exe:
        # batch setup must sync to %APP_ROOT_NORM% first, resolve %APP_ROOT_NORM%\bin\uv.exe
        # before %BUNDLE_ROOT_NORM%, use synced requirements/wheel, and skip WindowsApps exe launch.
        sync_pos = launcher.content.index(
            'copy /Y "%BUNDLE_ROOT_NORM%\\bin\\uv.exe" "%APP_ROOT_NORM%\\bin\\uv.exe"'
        )
        local_uv_pos = launcher.content.index(
            'set "UV_BIN=%APP_ROOT_NORM%\\bin\\uv.exe"'
        )
        bundle_uv_pos = launcher.content.index(
            'set "UV_BIN=%BUNDLE_ROOT_NORM%\\bin\\uv.exe"'
        )
        self.assertLess(sync_pos, local_uv_pos)
        self.assertLess(local_uv_pos, bundle_uv_pos)
        self.assertIn(
            'if /I not "%BUNDLE_ROOT_NORM%"=="%APP_ROOT_NORM%" goto uv_check_path',
            launcher.content,
        )
        self.assertIn(
            'set "REQ_PATH=%APP_ROOT_NORM%\\app\\requirements-desktop.txt"',
            launcher.content,
        )
        self.assertIn(
            'set "WHEEL_PATH=%APP_ROOT_NORM%\\app\\stepcovnet-2.1.0-py3-none-any.whl"',
            launcher.content,
        )
        self.assertIn(
            'if /I not "%BUNDLE_ROOT_NORM%"=="%APP_ROOT_NORM%" goto launch_gui_ps',
            launcher.content,
        )
        self.assertIn("CreateNoWindow=$true", launcher.content)
        self.assertIn(".venv\\Scripts\\python.exe", launcher.content)
        self.assertNotIn("stepcovnet-desktop-gui.exe", launcher.content)
        self.assertIn(
            'if exist "%APP_ROOT_NORM%\\cache\\uv_cache" rmdir /S /Q "%APP_ROOT_NORM%\\cache\\uv_cache"',
            launcher.content,
        )
        self.assertIn("stepcovnet-generate.exe", by_name["StepCOVNet CLI.bat"].content)
        self.assertIn(
            'set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"',
            by_name["StepCOVNet CLI.bat"].content,
        )
        self.assertIn("Launch StepCOVNet.bat", by_name["README-PORTABLE.txt"].content)
        self.assertIn("--gpu", by_name["README-PORTABLE.txt"].content)
        self.assertNotIn("ITGmania", by_name["README-PORTABLE.txt"].content)
        self.assertNotIn("OutFox", by_name["README-PORTABLE.txt"].content)

        ps1 = by_name["app/first_run_setup.ps1"]
        self.assertTrue(ps1.crlf)
        self.assertFalse(ps1.executable)
        self.assertIn("StepCOVNet Setup", ps1.content)
        for label in ('"Python"', '"Environment"', '"PyTorch"', '"Launch"'):
            self.assertIn(label, ps1.content)
        self.assertIn('"Details"', ps1.content)
        self.assertIn("FromArgb(6, 8, 12)", ps1.content)
        self.assertIn("FromArgb(12, 16, 25)", ps1.content)
        self.assertIn("FromArgb(56, 189, 248)", ps1.content)
        self.assertIn("$psi.CreateNoWindow = $true", ps1.content)
        self.assertIn("ReadLineAsync()", ps1.content)
        self.assertNotIn("add_OutputDataReceived", ps1.content)
        self.assertIn('"Retry CPU"', ps1.content)
        self.assertIn("[switch]$Gpu", ps1.content)
        self.assertIn("[switch]$TorchOnly", ps1.content)
        self.assertIn("[int]$WaitPid = 0", ps1.content)
        self.assertIn("Install NVIDIA GPU acceleration", ps1.content)
        self.assertIn('[string]$BundleRoot = ""', ps1.content)
        self.assertIn("$env:STEPCOVNET_BUNDLE_ROOT", ps1.content)
        self.assertIn("function Sync-BundleMetadata()", ps1.content)
        self.assertIn("$env:STEPCOVNET_BUNDLE_ROOT = $BundleNorm", ps1.content)
        # MSIX safety: Resolve-UvBinary must prefer synced $RootNorm\bin\uv.exe and
        # never execute $BundleNorm\bin\uv.exe or $BundleNorm\StepCOVNet.exe in WindowsApps.
        resolve_fn = ps1.content.split("function Resolve-UvBinary()", 1)[1].split(
            "function Quote-Arg", 1
        )[0]
        self.assertLess(
            resolve_fn.index('$localUv = "$RootNorm\\bin\\uv.exe"'),
            resolve_fn.index('$bundleUv = "$BundleNorm\\bin\\uv.exe"'),
        )
        self.assertIn("if ($BundleNorm -ieq $RootNorm)", resolve_fn)
        self.assertIn(
            '$script:ReqPath = "$RootNorm\\app\\requirements-desktop.txt"', ps1.content
        )
        self.assertIn(
            '$script:WheelPath = "$RootNorm\\app\\stepcovnet-2.1.0-py3-none-any.whl"',
            ps1.content,
        )
        self.assertIn(
            'elseif (($BundleNorm -ieq $RootNorm) -and (Test-Path -LiteralPath "$BundleNorm\\StepCOVNet.exe"))',
            ps1.content,
        )
        self.assertIn("Sysnative\\nvml.dll", ps1.content)
        self.assertIn("Sysnative\\nvidia-smi.exe", ps1.content)
        self.assertIn("$script:IsClosing", ps1.content)
        self.assertIn(
            "StepCOVNet is still running. Close it and click Retry.", ps1.content
        )
        self.assertIn('$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"', ps1.content)
        self.assertIn(
            '$uvItem = Get-Item -LiteralPath "$RootNorm\\cache\\uv_cache" -Force -ErrorAction SilentlyContinue',
            ps1.content,
        )
        self.assertIn("FileAttributes]::ReparsePoint", ps1.content)
        self.assertIn(
            "Remove-Item -LiteralPath $uvItem.FullName -Recurse -Force",
            ps1.content,
        )
        self.assertNotIn("stepcovnet-desktop-gui.exe", ps1.content)
        self.assertNotIn("pythonw.exe", ps1.content)
        self.assertIn('$script:ExpectedReq = "def456"', ps1.content)
        self.assertIn("$script:HasExistingRuntime", ps1.content)
        self.assertIn("Updating StepCOVNet", ps1.content)
        self.assertIn("$script:CurrentUpdateMode", ps1.content)
        self.assertIn(
            '($script:OldPy -eq $script:PythonVersion) -and ($script:OldBackend -ieq "online")',
            ps1.content,
        )
        self.assertIn('$script:CurrentUpdateMode -eq "offline_upgrade"', ps1.content)
        self.assertIn(
            'elseif ($Offline) { if ($script:HasExistingRuntime -and ($script:OldBackend -ine "online")) { $script:OldBackend } else { "cpu" } }',
            ps1.content,
        )
        self.assertIn("Fast update failed (exit $rc)", ps1.content)
        self.assertIn('set "OFFLINE_REQUESTED=1"', launcher.content)
        self.assertLess(
            launcher.content.index('for /f "tokens=1-6 delims=_"'),
            launcher.content.index('if "%OFFLINE_REQUESTED%"=="1"'),
        )
        self.assertIn("$script:ForceFullSetup = $true", ps1.content)
        self.assertIn(sha, ps1.content)
        self.assertEqual(
            portable_templates.extract_stamp_req_hash("2.2.0_py3.13_abc123_def456"),
            "def456",
        )
        self.assertEqual(portable_templates.extract_stamp_req_hash("short"), "")

    def test_template_validation_rejects_unsafe_tokens_and_bad_sha(self) -> None:
        for bad_val in (
            "",
            "../evil",
            "0.11;rm -rf /",
            "fast&calc",
            "-flag",
            ".hidden",
        ):
            with self.assertRaisesRegex(ValueError, "Unsafe characters"):
                portable_templates.validate_template_token(bad_val, field_name="test")

        with self.assertRaisesRegex(ValueError, "Unsupported platform"):
            portable_templates.build_platform_launchers(
                platform_id="freebsd-x64",
                version="2.1.0",
                wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
                python_version="3.13",
                stamp_id="stamp",
                uv_version="0.11.26",
                default_preset="fast",
            )

        with self.assertRaisesRegex(ValueError, "SHA-256"):
            portable_templates.build_platform_launchers(
                platform_id="windows-x64",
                version="2.1.0",
                wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
                python_version="3.13",
                stamp_id="stamp",
                uv_version="0.11.26",
                default_preset="fast",
                uv_archive_sha256="not-hex",
            )

    def test_extracted_submodules_public_api_and_facade_parity(self) -> None:
        sha = "c" * 64
        self.assertIs(
            portable_templates.validate_optional_sha256,
            portable_templates_common.validate_optional_sha256,
        )
        self.assertIs(
            portable_templates._validate_optional_sha256,
            portable_templates_common.validate_optional_sha256,
        )
        self.assertEqual(
            portable_templates_common.validate_optional_sha256("  " + sha.upper()),
            sha,
        )
        self.assertEqual(portable_templates_common.validate_optional_sha256("  "), "")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            portable_templates_common.validate_optional_sha256("xyz")

        ui_part = portable_templates_windows_gui_ui.render_windows_first_run_gui_ui(
            wheel_filename="stepcovnet-2.2.0-py3-none-any.whl",
            python_version="3.13",
            stamp_id="2.2.0_py3.13_abc123_def456",
            uv_version="0.11.26",
            uv_archive_sha256=sha,
            release_channel="nightly",
        )
        with self.assertRaisesRegex(ValueError, "Unsafe characters"):
            portable_templates_windows_gui_ui.render_windows_first_run_gui_ui(
                wheel_filename="../evil.whl",
                python_version="3.13",
                stamp_id="2.2.0_py3.13_abc123_def456",
                uv_version="0.11.26",
            )
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            portable_templates_windows_gui_ui.render_windows_first_run_gui_ui(
                wheel_filename="stepcovnet-2.2.0-py3-none-any.whl",
                python_version="3.13",
                stamp_id="2.2.0_py3.13_abc123_def456",
                uv_version="0.11.26",
                uv_archive_sha256="bad-sha",
            )
        worker_part = (
            portable_templates_windows_gui_worker.render_windows_first_run_gui_worker(
                wheel_filename="stepcovnet-2.2.0-py3-none-any.whl",
                release_channel="nightly",
            )
        )
        full_ps1 = (
            portable_templates_windows_gui_worker.render_windows_first_run_gui_ps1(
                wheel_filename="stepcovnet-2.2.0-py3-none-any.whl",
                python_version="3.13",
                stamp_id="2.2.0_py3.13_abc123_def456",
                uv_version="0.11.26",
                uv_archive_sha256=sha,
                release_channel="nightly",
            )
        )
        self.assertEqual(ui_part + worker_part, full_ps1)
        self.assertIn("StepCOVNet Nightly Setup", ui_part)
        self.assertIn("Waiting for StepCOVNet Nightly to close...", worker_part)
        with self.assertRaisesRegex(ValueError, "Unsafe characters"):
            portable_templates_windows_gui_worker.render_windows_first_run_gui_worker(
                wheel_filename="../evil.whl",
            )

        self.assertEqual(
            portable_templates.render_windows_cli_wrapper(),
            portable_templates_windows.render_windows_cli_wrapper(),
        )
        self.assertEqual(
            portable_templates.render_posix_cli_wrapper(),
            portable_templates_posix.render_posix_cli_wrapper(),
        )
        posix_no_sha = portable_templates_posix.render_posix_launcher(
            platform_id="linux-x64",
            wheel_filename="stepcovnet-2.2.0-py3-none-any.whl",
            python_version="3.13",
            stamp_id="2.2.0_py3.13_abc123_def456",
            uv_version="0.11.26",
            default_preset="fast",
            uv_archive_sha256="",
        )
        self.assertNotIn("expected_sha=", posix_no_sha)
        self.assertIn(
            "StepCOVNet Portable 2.2.0 (linux-x64)",
            portable_templates_posix.render_portable_readme(
                version="2.2.0",
                platform_id="linux-x64",
                python_version="3.13",
                default_preset="fast",
            ),
        )
        with self.assertRaisesRegex(ValueError, "Unsupported platform"):
            portable_templates_posix.render_portable_readme(
                version="2.2.0",
                platform_id="freebsd-x64",
                python_version="3.13",
                default_preset="fast",
            )
        with self.assertRaisesRegex(ValueError, "Unsafe characters"):
            portable_templates_posix.render_portable_readme(
                version="2.2.0;rm -rf /",
                platform_id="linux-x64",
                python_version="3.13",
                default_preset="fast",
            )


@pytest.mark.parametrize(
    ("platform_id", "expected_launcher"),
    [
        ("macos-arm64", "Launch StepCOVNet.command"),
        ("linux-x64", "launch-stepcovnet.sh"),
    ],
)
def test_posix_launchers_syntax_and_runtime_empty_args_with_symlink(
    platform_id: str, expected_launcher: str
) -> None:
    sha = "b" * 64
    files = portable_templates.build_platform_launchers(
        platform_id=platform_id,
        version="2.1.0",
        wheel_filename="stepcovnet-2.1.0-py3-none-any.whl",
        python_version="3.13",
        stamp_id="2.1.0_py3.13_abc123_def456",
        uv_version="0.11.26",
        default_preset="fast",
        uv_archive_sha256=sha,
    )
    by_name = {item.rel_path: item for item in files}
    assert set(by_name) == {
        expected_launcher,
        "stepcovnet-cli.sh",
        "README-PORTABLE.txt",
    }
    if platform_id == "macos-arm64":
        assert (
            "xattr -dr com.apple.quarantine" in by_name["README-PORTABLE.txt"].content
        )

    launcher_src = by_name[expected_launcher].content
    assert '${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}' in launcher_src
    assert "export HF_HUB_DISABLE_SYMLINKS_WARNING=1" in launcher_src
    assert 'rm -rf "$APP_ROOT/cache/uv_cache"' in launcher_src
    assert "--gpu)" in launcher_src
    assert sha in launcher_src

    if not shutil.which("bash"):
        return

    with tempfile.TemporaryDirectory() as tmp:
        bundle_root = pathlib.Path(tmp) / "O'Brien's StepCOVNet"
        bundle_root.mkdir(parents=True)
        for item in files:
            p = bundle_root / item.rel_path
            p.write_text(item.content, encoding="utf-8")
            if item.executable:
                p.chmod(0o755)
                syntax = subprocess.run(
                    ["bash", "-n", str(p)], capture_output=True, text=True, check=False
                )
                assert syntax.returncode == 0, f"bash -n failed: {syntax.stderr}"

        # Stub uv to fail loudly if plain launch accidentally triggers re-setup.
        fake_uv = bundle_root / "bin" / "uv"
        fake_uv.parent.mkdir(parents=True)
        fake_uv.write_text("#!/usr/bin/env bash\nexit 99\n", encoding="utf-8")
        fake_uv.chmod(0o755)

        fake_py = bundle_root / ".venv" / "bin" / "python"
        fake_py.parent.mkdir(parents=True)
        fake_py.write_text(
            '#!/usr/bin/env bash\nprintf "ARGS:%s\\n" "$*"\nprintf "ROOT:%s\\n" "$STEPCOVNET_APP_ROOT"\n',
            encoding="utf-8",
        )
        fake_py.chmod(0o755)
        # Pre-existing custom/opt-in backend stamp (e.g. "cu124" on Linux or "cpu" on macOS)
        # must be preserved on plain launch without wiping the venv via uv.
        saved_backend = "cpu" if platform_id == "macos-arm64" else "cu124"
        (bundle_root / ".venv" / ".stepcovnet-stamp").write_text(
            f"2.1.0_py3.13_abc123_def456_{saved_backend}\n", encoding="utf-8"
        )

        symlink_dir = pathlib.Path(tmp) / "desktop_link"
        symlink_dir.mkdir()
        link_path = symlink_dir / expected_launcher
        link_path.symlink_to(bundle_root / expected_launcher)

        env = dict(os.environ)
        env["CDPATH"] = str(tmp)
        env.pop("STEPCOVNET_TORCH_BACKEND", None)

        run_empty = subprocess.run(
            ["bash", str(link_path)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert run_empty.returncode == 0, f"stderr: {run_empty.stderr}"
        assert f"ROOT:{bundle_root.resolve()}" in run_empty.stdout

        run_args = subprocess.run(
            ["bash", str(link_path), "--check"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert run_args.returncode == 0, f"stderr: {run_args.stderr}"
        assert "--check" in run_args.stdout

        # App-only upgrade (same Python 3.13 & req hash def456, new version/wheel)
        # must preserve saved backend and ONLY reinstall the local wheel (no venv --clear or pip -r).
        uv_log = bundle_root / "uv_calls.log"
        fake_uv.write_text(
            "#!/usr/bin/env bash\n"
            f'printf "%s\\n" "$*" >> "{uv_log}"\n'
            'if [[ "$1" == "venv" || "$1" == "python" ]]; then exit 88; fi\n'
            'if [[ "$*" == *" -r "* ]]; then exit 87; fi\n'
            "exit 0\n",
            encoding="utf-8",
        )
        fake_uv.chmod(0o755)
        (bundle_root / ".venv" / ".stepcovnet-stamp").write_text(
            f"2.0.9_py3.13_oldwhl_def456_{saved_backend}\n", encoding="utf-8"
        )
        run_wheel_upgrade = subprocess.run(
            ["bash", str(link_path)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert run_wheel_upgrade.returncode == 0, f"stderr: {run_wheel_upgrade.stderr}"
        uv_lines = uv_log.read_text(encoding="utf-8").splitlines()
        assert len(uv_lines) == 1
        assert "--no-deps --force-reinstall" in uv_lines[0]
        assert (bundle_root / ".venv" / ".stepcovnet-stamp").read_text(
            encoding="utf-8"
        ).strip() == f"2.1.0_py3.13_abc123_def456_{saved_backend}"

        # Requirements delta upgrade (same Python 3.13 & backend, different req hash)
        # runs incremental pip -r + wheel without calling venv --clear or python install.
        uv_log.unlink()
        fake_uv.write_text(
            "#!/usr/bin/env bash\n"
            f'printf "%s\\n" "$*" >> "{uv_log}"\n'
            'if [[ "$1" == "venv" || "$1" == "python" ]]; then exit 88; fi\n'
            "exit 0\n",
            encoding="utf-8",
        )
        fake_uv.chmod(0o755)
        (bundle_root / ".venv" / ".stepcovnet-stamp").write_text(
            f"2.0.9_py3.13_oldwhl_oldreq_{saved_backend}\n", encoding="utf-8"
        )
        run_deps_upgrade = subprocess.run(
            ["bash", str(link_path)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert run_deps_upgrade.returncode == 0, f"stderr: {run_deps_upgrade.stderr}"
        uv_deps_lines = uv_log.read_text(encoding="utf-8").splitlines()
        assert len(uv_deps_lines) == 2
        assert f"--torch-backend {saved_backend}" in uv_deps_lines[0]
        assert "-r " in uv_deps_lines[0]
        assert "--no-deps --force-reinstall" in uv_deps_lines[1]

        # If in-place wheel update fails (corrupt venv), cleanly falls back to full 4-step setup.
        uv_log.unlink()
        fail_once = bundle_root / ".fail_once"
        fail_once.write_text("1", encoding="utf-8")
        fake_uv.write_text(
            "#!/usr/bin/env bash\n"
            f'printf "%s\\n" "$*" >> "{uv_log}"\n'
            f'if [[ -f "{fail_once}" && "$*" == *"--no-deps"* ]]; then rm -f "{fail_once}"; exit 1; fi\n'
            "exit 0\n",
            encoding="utf-8",
        )
        fake_uv.chmod(0o755)
        (bundle_root / ".venv" / ".stepcovnet-stamp").write_text(
            f"2.0.9_py3.13_oldwhl_def456_{saved_backend}\n", encoding="utf-8"
        )
        run_fallback = subprocess.run(
            ["bash", str(link_path)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert run_fallback.returncode == 0, f"stderr: {run_fallback.stderr}"
        uv_fb_lines = uv_log.read_text(encoding="utf-8").splitlines()
        assert any(
            line.startswith("venv ") and "--clear" in line for line in uv_fb_lines
        )

        # Explicit --reinstall / --gpu overrides trigger full rebuild with chosen backend.
        uv_log.unlink()
        fake_uv.write_text(
            f'#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "{uv_log}"\nexit 0\n',
            encoding="utf-8",
        )
        fake_uv.chmod(0o755)
        run_reinstall = subprocess.run(
            ["bash", str(link_path), "--reinstall", "--gpu"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert run_reinstall.returncode == 0, f"stderr: {run_reinstall.stderr}"
        uv_re_lines = uv_log.read_text(encoding="utf-8").splitlines()
        assert any(
            line.startswith("venv ") and "--clear" in line for line in uv_re_lines
        )
        assert (bundle_root / ".venv" / ".stepcovnet-stamp").read_text(
            encoding="utf-8"
        ).strip() == "2.1.0_py3.13_abc123_def456_auto"
