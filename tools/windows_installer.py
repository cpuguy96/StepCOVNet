"""Build native Windows .exe desktop installer (NSIS) for StepCOVNet."""

from __future__ import annotations

import argparse
import collections.abc
import dataclasses
import hashlib
import pathlib
import re
import shutil
import subprocess
import tempfile

from tools import portable_templates

_HASH_CHUNK_BYTES: int = 1024 * 1024
_MAKENSIS_TIMEOUT_SEC: float = 300.0
_PE_MAGIC: bytes = b"MZ"
_VERSION_DIGITS_RE = re.compile(r"\d+")


@dataclasses.dataclass(frozen=True)
class WindowsInstallerResult:
    """Output artifacts produced by :func:`build_windows_installer`.

    Attributes:
        installer_path: Path to the compiled ``StepCOVNet-Setup-*.exe`` file.
        sha256_path: Path to the companion ``.exe.sha256`` checksum file.
        installer_sha256: Lowercase 64-character hex SHA-256 digest of the installer.
        installer_size_bytes: Installer binary size in bytes.
    """

    installer_path: pathlib.Path
    sha256_path: pathlib.Path
    installer_sha256: str
    installer_size_bytes: int


def normalize_win32_version(version: str) -> str:
    """Convert a package version string into a 4-part Win32 ``X.Y.Z.W`` version.

    Args:
        version: Package version string (e.g. ``"2.1.0"`` or ``"2.1.0rc1"``).

    Returns:
        Four-part numeric version string accepted by NSIS ``VIProductVersion``.
    """
    parts = [int(tok) % 65536 for tok in _VERSION_DIGITS_RE.findall(version)[:4]]
    while len(parts) < 4:
        parts.append(0)
    return ".".join(str(p) for p in parts)


def _escape_nsis_str(value: str) -> str:
    """Escape a literal value for inclusion inside double-quoted NSIS strings."""
    return (
        value.replace("$", "$$")
        .replace('"', '$\\"')
        .replace("\r", "")
        .replace("\n", "")
    )


def _compute_sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def render_windows_exe_launcher_nsi(
    *,
    version: str,
    stamp_id: str,
    output_exe: pathlib.Path,
    icon_path: pathlib.Path | None = None,
) -> str:
    """Render the NSIS script for the native ``StepCOVNet.exe`` desktop launcher stub.

    The compiled ``StepCOVNet.exe`` checks whether ``.venv\\.stepcovnet-stamp``
    starts with ``{stamp_id}_`` (plus a non-empty backend suffix):
    - When ``--console``, ``--check``, or ``--no-gui`` is passed, it delegates
      to ``Launch StepCOVNet.bat`` in console mode.
    - When ready, it spawns ``.venv\\Scripts\\stepcovnet-desktop-gui.exe`` (if
      present) or ``.venv\\Scripts\\pythonw.exe`` directly via Win32
      ``CreateProcessW`` with ``CREATE_NO_WINDOW`` (``0x08000000``) so zero CMD
      window flashes or stays open even when ``uv`` ships a console-subsystem
      ``pythonw.exe``.
    - On first run (or after an upgrade), it launches the hidden dark native
      WinForms setup script ``app\\first_run_setup.ps1`` (falling back to
      ``Launch StepCOVNet.bat`` if PowerShell setup is absent or fails to spawn).

    Args:
        version: Package version string.
        stamp_id: Deterministic bundle version + wheel digest stamp string.
        output_exe: Output path for the compiled ``StepCOVNet.exe`` binary.
        icon_path: Optional ``.ico`` file path to embed as the launcher icon.

    Returns:
        NSIS script source string.
    """
    safe_ver = portable_templates.validate_template_token(version, field_name="version")
    safe_stamp = portable_templates.validate_template_token(
        stamp_id, field_name="stamp_id"
    )
    win_ver = normalize_win32_version(safe_ver)
    out_posix = _escape_nsis_str(output_exe.as_posix())
    icon_line = (
        f'Icon "{_escape_nsis_str(icon_path.as_posix())}"\n'
        if icon_path is not None
        else ""
    )

    return f"""; Auto-generated StepCOVNet native Windows GUI launcher stub
Unicode true
!include "FileFunc.nsh"
Name "StepCOVNet"
OutFile "{out_posix}"
RequestExecutionLevel user
SilentInstall silent
AutoCloseWindow true
{icon_line}
VIProductVersion "{win_ver}"
VIAddVersionKey "ProductName" "StepCOVNet"
VIAddVersionKey "FileDescription" "StepCOVNet Desktop Launcher"
VIAddVersionKey "FileVersion" "{safe_ver}"
VIAddVersionKey "ProductVersion" "{safe_ver}"
VIAddVersionKey "CompanyName" "StepCOVNet"
VIAddVersionKey "LegalCopyright" "Apache-2.0 License"

!define EXPECTED_STAMP_PREFIX "{safe_stamp}_"
!define EXPECTED_PREFIX_LEN "{len(safe_stamp) + 1}"
!define CREATE_NO_WINDOW "0x08000000"

Section
  SetOutPath "$EXEDIR"
  ${{GetParameters}} $R0
  ${{GetOptions}} $R0 "--console" $R1
  IfErrors check_flag_check run_bootstrap_console
check_flag_check:
  ${{GetOptions}} $R0 "--check" $R1
  IfErrors check_flag_nogui run_bootstrap_console
check_flag_nogui:
  ${{GetOptions}} $R0 "--no-gui" $R1
  IfErrors check_flag_cpu run_bootstrap_console
check_flag_cpu:
  ${{GetOptions}} $R0 "--cpu" $R1
  IfErrors check_flag_reinstall run_bootstrap_console
check_flag_reinstall:
  ${{GetOptions}} $R0 "--reinstall" $R1
  IfErrors check_runtime run_bootstrap_console

check_runtime:
  IfFileExists "$EXEDIR\\.venv\\Scripts\\stepcovnet-desktop-gui.exe" check_stamp
  IfFileExists "$EXEDIR\\.venv\\Scripts\\pythonw.exe" check_stamp run_bootstrap

check_stamp:
  IfFileExists "$EXEDIR\\.venv\\.stepcovnet-stamp" 0 run_bootstrap
  ClearErrors
  FileOpen $0 "$EXEDIR\\.venv\\.stepcovnet-stamp" r
  IfErrors run_bootstrap
  FileRead $0 $1
  FileClose $0

trim_loop:
  StrCpy $2 $1 "" -1
  StrCmp $2 "$\\r" trim_char
  StrCmp $2 "$\\n" trim_char
  StrCmp $2 " " trim_char
  Goto trim_done
trim_char:
  StrCpy $1 $1 -1
  Goto trim_loop
trim_done:
  StrLen $4 $1
  IntCmpU $4 ${{EXPECTED_PREFIX_LEN}} run_bootstrap run_bootstrap check_prefix
check_prefix:
  StrCpy $3 $1 ${{EXPECTED_PREFIX_LEN}}
  StrCmp $3 "${{EXPECTED_STAMP_PREFIX}}" launch_direct run_bootstrap

launch_direct:
  IfFileExists "$EXEDIR\\.venv\\Scripts\\stepcovnet-desktop-gui.exe" launch_gui_exe launch_pyw

launch_gui_exe:
  StrCpy $9 '"$EXEDIR\\.venv\\Scripts\\stepcovnet-desktop-gui.exe" --app-root "$EXEDIR\\."'
  Goto spawn_hidden

launch_pyw:
  StrCpy $9 '"$EXEDIR\\.venv\\Scripts\\pythonw.exe" -m stepcovnet.generator.desktop_launch --app-root "$EXEDIR\\."'

spawn_hidden:
  StrCpy $3 "$EXEDIR"
  StrLen $4 $3
  IntCmp $4 2 fix_drive_cwd cwd_ready cwd_ready
fix_drive_cwd:
  StrCpy $3 "$3\\"
cwd_ready:
  System::Call '*(i 68, p 0, p 0, p 0, i 0, i 0, i 0, i 0, i 0, i 0, i 0, i 0, i 0, p 0, p 0, p 0, p 0) p .r5'
  System::Call '*(p 0, p 0, i 0, i 0) p .r6'
  System::Call 'kernel32::CreateProcessW(p 0, w r9, p 0, p 0, i 0, i ${{CREATE_NO_WINDOW}}, p 0, w r3, p r5, p r6) i .r4'
  IntCmp $4 0 spawn_cleanup
  System::Call '*$6(p .r7, p .r8)'
  IntCmp $7 0 skip_close_proc
  System::Call 'kernel32::CloseHandle(p r7)'
skip_close_proc:
  IntCmp $8 0 spawn_cleanup
  System::Call 'kernel32::CloseHandle(p r8)'
spawn_cleanup:
  System::Free $5
  System::Free $6
  IntCmp $4 0 run_bootstrap_console
  Goto done

run_bootstrap:
  IfFileExists "$EXEDIR\\app\\first_run_setup.ps1" 0 run_bootstrap_console
  StrCpy $9 '"$SYSDIR\\WindowsPowerShell\\v1.0\\powershell.exe" -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "$EXEDIR\\app\\first_run_setup.ps1" -AppRoot "$EXEDIR\\."'
  Goto spawn_hidden

run_bootstrap_console:
  StrCmp $R0 "" run_bat_plain run_bat_args
run_bat_plain:
  Exec '"$SYSDIR\\cmd.exe" /c ""$EXEDIR\\Launch StepCOVNet.bat""'
  Goto done
run_bat_args:
  Exec '"$SYSDIR\\cmd.exe" /c ""$EXEDIR\\Launch StepCOVNet.bat" $R0"'

done:
SectionEnd
"""


def render_windows_setup_nsi(
    *,
    version: str,
    source_dir: pathlib.Path,
    output_exe: pathlib.Path,
    icon_path: pathlib.Path | None = None,
) -> str:
    """Render the NSIS Modern UI 2 script for ``StepCOVNet-Setup-*.exe``.

    Installs cleanly per-user into ``%LocalAppData%\\Programs\\StepCOVNet``
    without Admin/UAC prompts, adds Start Menu and Desktop shortcuts pointing to
    ``StepCOVNet.exe``, registers an entry in Windows Installed Apps, and offers
    to launch StepCOVNet directly from the Finish page.

    Args:
        version: Package version string (e.g. ``"2.1.0"``).
        source_dir: Directory containing the staged Windows bundle + ``StepCOVNet.exe``.
        output_exe: Destination path for the compiled setup ``.exe``.
        icon_path: Optional ``.ico`` file path for the installer and uninstaller.

    Returns:
        NSIS Modern UI 2 script source string.
    """
    safe_ver = portable_templates.validate_template_token(version, field_name="version")
    win_ver = normalize_win32_version(safe_ver)
    src_posix = _escape_nsis_str(source_dir.as_posix())
    out_posix = _escape_nsis_str(output_exe.as_posix())
    mui_icon_lines = ""
    if icon_path is not None:
        ico_posix = _escape_nsis_str(icon_path.as_posix())
        mui_icon_lines = (
            f'!define MUI_ICON "{ico_posix}"\n!define MUI_UNICON "{ico_posix}"\n'
        )

    return f"""; Auto-generated StepCOVNet Windows Setup Installer (NSIS MUI2)
Unicode true
!include "MUI2.nsh"

!define APP_NAME "StepCOVNet"
!define APP_VERSION "{safe_ver}"
!define UNINST_KEY "Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\StepCOVNet"

Name "${{APP_NAME}} ${{APP_VERSION}}"
OutFile "{out_posix}"
InstallDir "$LOCALAPPDATA\\Programs\\StepCOVNet"
InstallDirRegKey HKCU "${{UNINST_KEY}}" "InstallLocation"
RequestExecutionLevel user
SetCompressor /SOLID lzma

VIProductVersion "{win_ver}"
VIAddVersionKey "ProductName" "StepCOVNet"
VIAddVersionKey "FileDescription" "StepCOVNet Desktop Installer"
VIAddVersionKey "FileVersion" "{safe_ver}"
VIAddVersionKey "ProductVersion" "{safe_ver}"
VIAddVersionKey "CompanyName" "StepCOVNet"
VIAddVersionKey "LegalCopyright" "Apache-2.0 License"

{mui_icon_lines}!define MUI_ABORTWARNING
!define MUI_WELCOMEPAGE_TITLE "StepCOVNet Setup"
!define MUI_WELCOMEPAGE_TEXT "Install StepCOVNet ${{APP_VERSION}} for your user account (no admin required).$\\r$\\n$\\r$\\nFirst launch installs an isolated Python 3.13 + PyTorch runtime inside the install folder."
!define MUI_FINISHPAGE_RUN "$INSTDIR\\StepCOVNet.exe"
!define MUI_FINISHPAGE_RUN_TEXT "Launch StepCOVNet"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

Section "StepCOVNet" SecMain
  SetOutPath "$INSTDIR"
  File /r "{src_posix}/*"
  WriteUninstaller "$INSTDIR\\Uninstall.exe"

  CreateDirectory "$SMPROGRAMS\\StepCOVNet"
  CreateShortCut "$SMPROGRAMS\\StepCOVNet\\StepCOVNet.lnk" "$INSTDIR\\StepCOVNet.exe" "" "$INSTDIR\\StepCOVNet.exe" 0
  CreateShortCut "$SMPROGRAMS\\StepCOVNet\\StepCOVNet CLI.lnk" "$INSTDIR\\StepCOVNet CLI.bat" "" "$INSTDIR\\StepCOVNet.exe" 0
  CreateShortCut "$SMPROGRAMS\\StepCOVNet\\Uninstall StepCOVNet.lnk" "$INSTDIR\\Uninstall.exe" "" "$INSTDIR\\Uninstall.exe" 0
  CreateShortCut "$DESKTOP\\StepCOVNet.lnk" "$INSTDIR\\StepCOVNet.exe" "" "$INSTDIR\\StepCOVNet.exe" 0

  WriteRegStr HKCU "${{UNINST_KEY}}" "DisplayName" "${{APP_NAME}}"
  WriteRegStr HKCU "${{UNINST_KEY}}" "DisplayVersion" "${{APP_VERSION}}"
  WriteRegStr HKCU "${{UNINST_KEY}}" "Publisher" "StepCOVNet"
  WriteRegStr HKCU "${{UNINST_KEY}}" "URLInfoAbout" "https://stepcov.net"
  WriteRegStr HKCU "${{UNINST_KEY}}" "DisplayIcon" "$INSTDIR\\StepCOVNet.exe"
  WriteRegStr HKCU "${{UNINST_KEY}}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${{UNINST_KEY}}" "UninstallString" '"$INSTDIR\\Uninstall.exe"'
  WriteRegDWORD HKCU "${{UNINST_KEY}}" "NoModify" 1
  WriteRegDWORD HKCU "${{UNINST_KEY}}" "NoRepair" 1
SectionEnd

Section "Uninstall"
  Delete "$DESKTOP\\StepCOVNet.lnk"
  Delete "$SMPROGRAMS\\StepCOVNet\\StepCOVNet.lnk"
  Delete "$SMPROGRAMS\\StepCOVNet\\StepCOVNet CLI.lnk"
  Delete "$SMPROGRAMS\\StepCOVNet\\Uninstall StepCOVNet.lnk"
  RMDir "$SMPROGRAMS\\StepCOVNet"

  Delete "$INSTDIR\\StepCOVNet.exe"
  Delete "$INSTDIR\\Launch StepCOVNet.bat"
  Delete "$INSTDIR\\StepCOVNet CLI.bat"
  Delete "$INSTDIR\\README-PORTABLE.txt"
  Delete "$INSTDIR\\Uninstall.exe"
  RMDir /r "$INSTDIR\\app"
  RMDir /r "$INSTDIR\\bin"
  RMDir /r "$INSTDIR\\resources"
  RMDir /r "$INSTDIR\\python"
  RMDir /r "$INSTDIR\\.venv"
  RMDir /r "$INSTDIR\\cache"
  RMDir /r "$INSTDIR\\models"
  RMDir "$INSTDIR"

  DeleteRegKey HKCU "${{UNINST_KEY}}"
SectionEnd
"""


def _run_makensis(makensis_exe: str, nsi_path: pathlib.Path) -> None:
    res = subprocess.run(
        [makensis_exe, "-V2", str(nsi_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=_MAKENSIS_TIMEOUT_SEC,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"makensis failed for {nsi_path.name} (exit {res.returncode}):\n"
            f"stdout: {res.stdout}\nstderr: {res.stderr}"
        )


def build_windows_installer(
    *,
    staging_dir: pathlib.Path,
    output_dir: pathlib.Path,
    version: str,
    stamp_id: str,
    icon_path: pathlib.Path | None = None,
    makensis_bin: str | None = None,
) -> WindowsInstallerResult:
    """Compile ``StepCOVNet-Setup-<version>-windows-x64.exe`` from a staged bundle.

    Copies ``staging_dir`` into an isolated temporary workspace, compiles the
    native ``StepCOVNet.exe`` launcher stub inside it, then builds the compressed
    NSIS Modern UI 2 installer ``.exe`` and companion ``.exe.sha256`` into
    ``output_dir``.

    Args:
        staging_dir: Unpacked Windows portable bundle directory.
        output_dir: Destination directory for the setup ``.exe`` and ``.sha256``.
        version: Package version string.
        stamp_id: Deterministic bundle stamp string verified by ``StepCOVNet.exe``.
        icon_path: Optional ``.ico`` file embedded in both binaries.
        makensis_bin: Optional explicit path to the ``makensis`` executable.

    Returns:
        :class:`WindowsInstallerResult` with installer path, SHA-256, and size.

    Raises:
        FileNotFoundError: If ``staging_dir``, ``icon_path``, or ``makensis`` is missing.
        RuntimeError: If ``makensis`` fails or produces an invalid executable.
    """
    src_dir = staging_dir.resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Staging directory not found: {src_dir}")

    resolved_icon: pathlib.Path | None = None
    if icon_path is not None:
        cand_icon = icon_path.resolve()
        if not cand_icon.is_file():
            raise FileNotFoundError(f"Icon file not found: {cand_icon}")
        resolved_icon = cand_icon

    makensis_exe = makensis_bin or shutil.which("makensis")
    if not makensis_exe:
        raise FileNotFoundError(
            "makensis (NSIS) not found on PATH. Install NSIS (`apt-get install nsis` "
            "on Linux or `choco install nsis` on Windows) to build the .exe installer."
        )

    safe_ver = portable_templates.validate_template_token(version, field_name="version")
    safe_stamp = portable_templates.validate_template_token(
        stamp_id, field_name="stamp_id"
    )
    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    installer_path = out_dir / f"StepCOVNet-Setup-{safe_ver}-windows-x64.exe"

    with tempfile.TemporaryDirectory(prefix="stepcovnet_nsis_") as tmp:
        tmp_p = pathlib.Path(tmp)
        payload_dir = tmp_p / "payload"
        shutil.copytree(src_dir, payload_dir)

        launcher_exe = payload_dir / "StepCOVNet.exe"
        launcher_nsi = tmp_p / "launcher.nsi"
        launcher_nsi.write_text(
            render_windows_exe_launcher_nsi(
                version=safe_ver,
                stamp_id=safe_stamp,
                output_exe=launcher_exe,
                icon_path=resolved_icon,
            ),
            encoding="utf-8",
        )
        _run_makensis(makensis_exe, launcher_nsi)
        if not launcher_exe.is_file() or launcher_exe.read_bytes()[:2] != _PE_MAGIC:
            raise RuntimeError(f"Expected valid Win32 PE launcher at {launcher_exe}")

        setup_nsi = tmp_p / "setup.nsi"
        setup_nsi.write_text(
            render_windows_setup_nsi(
                version=safe_ver,
                source_dir=payload_dir,
                output_exe=installer_path,
                icon_path=resolved_icon,
            ),
            encoding="utf-8",
        )
        _run_makensis(makensis_exe, setup_nsi)

    if not installer_path.is_file() or installer_path.read_bytes()[:2] != _PE_MAGIC:
        raise RuntimeError(f"Expected valid Win32 PE installer at {installer_path}")

    digest = _compute_sha256(installer_path)
    sha256_path = installer_path.with_suffix(".exe.sha256")
    sha256_path.write_text(f"{digest}  {installer_path.name}\n", encoding="utf-8")
    return WindowsInstallerResult(
        installer_path=installer_path,
        sha256_path=sha256_path,
        installer_sha256=digest,
        installer_size_bytes=installer_path.stat().st_size,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``tools.windows_installer``.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        description="Compile a native Windows NSIS .exe installer from a staged portable bundle."
    )
    parser.add_argument(
        "--staging-dir",
        required=True,
        help="Path to the unpacked Windows portable bundle staging directory.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for StepCOVNet-Setup-<version>-windows-x64.exe.",
    )
    parser.add_argument(
        "--version",
        required=True,
        help="StepCOVNet version string (e.g. 2.1.0).",
    )
    parser.add_argument(
        "--stamp-id",
        required=True,
        help="Bundle stamp_id written to app/bundle_manifest.json.",
    )
    parser.add_argument(
        "--icon",
        default=None,
        help="Optional .ico file path embedded in the setup and launcher executables.",
    )
    parser.add_argument(
        "--makensis",
        default=None,
        help="Optional explicit path to the makensis executable.",
    )
    return parser


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for compiling the Windows ``.exe`` installer."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    result = build_windows_installer(
        staging_dir=pathlib.Path(args.staging_dir),
        output_dir=pathlib.Path(args.output_dir),
        version=str(args.version),
        stamp_id=str(args.stamp_id),
        icon_path=pathlib.Path(args.icon) if args.icon else None,
        makensis_bin=str(args.makensis) if args.makensis else None,
    )
    size_mb = result.installer_size_bytes / (1024 * 1024)
    print(
        f"[windows_installer] Built {result.installer_path.name} "
        f"({size_mb:.2f} MiB, sha256={result.installer_sha256[:16]}...)"
    )
    return 0


__all__ = [
    "WindowsInstallerResult",
    "build_parser",
    "build_windows_installer",
    "main",
    "normalize_win32_version",
    "render_windows_exe_launcher_nsi",
    "render_windows_setup_nsi",
]


if __name__ == "__main__":
    raise SystemExit(main())
