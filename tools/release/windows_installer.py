"""Build native Windows .exe desktop installer (NSIS) for StepCOVNet."""

from __future__ import annotations

import argparse
import collections.abc
import dataclasses
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import urllib.parse

from tools.release import license_compliance, portable_templates, windows_signing

_MAKENSIS_TIMEOUT_SEC: float = 300.0
_SIGN_TIMEOUT_SEC: float = 120.0
_PE_MAGIC: bytes = windows_signing.PE_MAGIC
_VERSION_DIGITS_RE = re.compile(r"\d+")
DEFAULT_TIMESTAMP_URL: str = "https://timestamp.digicert.com"
SIGN_CERT_PASSWORD_ENV_VAR: str = "STEPCOVNET_SIGN_CERT_PASSWORD"

has_authenticode_signature = windows_signing.has_authenticode_signature
write_installer_sha256 = windows_signing.write_installer_sha256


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


def render_windows_exe_launcher_nsi(
    *,
    version: str,
    stamp_id: str,
    output_exe: pathlib.Path,
    icon_path: pathlib.Path | None = None,
    msix_mode: bool = False,
    channel: str = "stable",
) -> str:
    """Render the NSIS script for the native ``StepCOVNet.exe`` desktop launcher stub.

    The compiled ``StepCOVNet.exe`` checks whether ``.venv\\.stepcovnet-stamp``
    starts with ``{stamp_id}_`` (plus a non-empty backend suffix):
    - When ``msix_mode=False`` (standalone installer / portable folder), both
      read-only bundle assets and writable runtime data live under ``$EXEDIR``.
    - When ``msix_mode=True`` (Microsoft Store MSIX package installed under
      read-only ``WindowsApps``), read-only bundle assets stay in ``$EXEDIR``
      while writable ``.venv``, ``python``, ``cache``, and ``models`` live under
      ``$LOCALAPPDATA\\StepCOVNet`` (MSIX-virtualized per-user AppData).
    - When ``--console``, ``--check``, or ``--no-gui`` is passed, it delegates
      to ``Launch StepCOVNet.bat`` in console mode.
    - When ``--cpu``, ``--gpu``, or ``--reinstall`` is passed, it delegates to
      ``app\\first_run_setup.ps1`` (or ``Launch StepCOVNet.bat`` fallback).
    - When ready, it spawns ``.venv\\Scripts\\python.exe`` directly via Win32
      ``CreateProcessW`` with ``CREATE_NO_WINDOW`` (``0x08000000``) so zero CMD
      or Windows Terminal window flashes or stays open. (Going through a GUI
      trampoline like ``stepcovnet-desktop-gui.exe`` drops ``CREATE_NO_WINDOW``
      and lets ``uv``'s CUI ``pythonw.exe`` trampoline spawn a visible console.)
    - On first run (or after an upgrade), it launches the hidden dark native
      WinForms setup script ``app\\first_run_setup.ps1`` (falling back to
      ``Launch StepCOVNet.bat`` if PowerShell setup is absent or fails to spawn).

    Args:
        version: Package version string.
        stamp_id: Deterministic bundle version + wheel digest stamp string.
        output_exe: Output path for the compiled ``StepCOVNet.exe`` binary.
        icon_path: Optional ``.ico`` file path to embed as the launcher icon.
        msix_mode: When ``True``, store writable runtime/model data in
            ``$LOCALAPPDATA\\StepCOVNet`` while reading bundle payload from
            read-only ``$EXEDIR``.

    Returns:
        NSIS script source string.
    """
    safe_ver = portable_templates.validate_template_token(version, field_name="version")
    safe_stamp = portable_templates.validate_template_token(
        stamp_id, field_name="stamp_id"
    )
    app_name = portable_templates.resolve_app_display_name(channel)
    win_ver = normalize_win32_version(safe_ver)
    out_posix = _escape_nsis_str(output_exe.as_posix())
    icon_line = (
        f'Icon "{_escape_nsis_str(icon_path.as_posix())}"\n'
        if icon_path is not None
        else ""
    )
    msix_data_root = f"$LOCALAPPDATA\\{app_name}"
    data_root = msix_data_root if msix_mode else "$EXEDIR"
    msix_init_lines = (
        f'  CreateDirectory "{msix_data_root}"\n'
        '  System::Call \'kernel32::SetEnvironmentVariableW(w "STEPCOVNET_BUNDLE_ROOT", w "$EXEDIR")\'\n'
        f'  System::Call \'kernel32::SetEnvironmentVariableW(w "STEPCOVNET_APP_ROOT", w "{msix_data_root}")\'\n'
        if msix_mode
        else ""
    )
    ps_bundle_arg = ' -BundleRoot "$EXEDIR\\."' if msix_mode else ""

    return f"""; Auto-generated {app_name} native Windows GUI launcher stub
Unicode true
!include "FileFunc.nsh"
Name "{app_name}"
OutFile "{out_posix}"
RequestExecutionLevel user
SilentInstall silent
AutoCloseWindow true
{icon_line}
VIProductVersion "{win_ver}"
VIAddVersionKey "ProductName" "{app_name}"
VIAddVersionKey "FileDescription" "{app_name} Desktop Launcher"
VIAddVersionKey "FileVersion" "{safe_ver}"
VIAddVersionKey "ProductVersion" "{safe_ver}"
VIAddVersionKey "CompanyName" "StepCOVNet"
VIAddVersionKey "LegalCopyright" "{license_compliance.LEGAL_COPYRIGHT}"

!define EXPECTED_STAMP_PREFIX "{safe_stamp}_"
!define EXPECTED_PREFIX_LEN "{len(safe_stamp) + 1}"
!define CREATE_NO_WINDOW "0x08000000"

Section
{msix_init_lines}  SetOutPath "{data_root}"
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
  IfErrors check_flag_gpu run_bootstrap_cpu
check_flag_gpu:
  ${{GetOptions}} $R0 "--gpu" $R1
  IfErrors check_flag_reinstall run_bootstrap_gpu
check_flag_reinstall:
  ${{GetOptions}} $R0 "--reinstall" $R1
  IfErrors check_runtime run_bootstrap_reinstall

check_runtime:
  IfFileExists "{data_root}\\.venv\\Scripts\\python.exe" check_stamp run_bootstrap

check_stamp:
  IfFileExists "{data_root}\\.venv\\.stepcovnet-stamp" 0 run_bootstrap
  ClearErrors
  FileOpen $0 "{data_root}\\.venv\\.stepcovnet-stamp" r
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
  StrCpy $8 "{data_root}\\.venv\\Scripts\\python.exe"
  StrCpy $9 '"{data_root}\\.venv\\Scripts\\python.exe" -m stepcovnet.desktop.launch --app-root "{data_root}\\."'

spawn_hidden:
  StrCpy $3 "{data_root}"
  StrLen $4 $3
  IntCmp $4 2 fix_drive_cwd cwd_ready cwd_ready
fix_drive_cwd:
  StrCpy $3 "$3\\"
cwd_ready:
  System::Call '*(i 68, p 0, p 0, p 0, i 0, i 0, i 0, i 0, i 0, i 0, i 0, i 0, i 0, p 0, p 0, p 0, p 0) p .r5'
  System::Call '*(p 0, p 0, i 0, i 0) p .r6'
  System::Call 'kernel32::CreateProcessW(w r8, w r9, p 0, p 0, i 0, i ${{CREATE_NO_WINDOW}}, p 0, w r3, p r5, p r6) i .r4'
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
  StrCpy $2 ""
  Goto run_bootstrap_ps1

run_bootstrap_cpu:
  StrCpy $2 " -Cpu"
  Goto run_bootstrap_ps1

run_bootstrap_gpu:
  StrCpy $2 " -Gpu"
  Goto run_bootstrap_ps1

run_bootstrap_reinstall:
  StrCpy $2 " -Reinstall"

run_bootstrap_ps1:
  IfFileExists "$EXEDIR\\app\\first_run_setup.ps1" 0 run_bootstrap_console
  IfFileExists "$WINDIR\\Sysnative\\WindowsPowerShell\\v1.0\\powershell.exe" use_ps64 use_ps_sysdir
use_ps64:
  StrCpy $8 "$WINDIR\\Sysnative\\WindowsPowerShell\\v1.0\\powershell.exe"
  Goto build_ps_cmd
use_ps_sysdir:
  StrCpy $8 "$SYSDIR\\WindowsPowerShell\\v1.0\\powershell.exe"
build_ps_cmd:
  StrCpy $9 '"$8" -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "$EXEDIR\\app\\first_run_setup.ps1" -AppRoot "{data_root}\\."{ps_bundle_arg}$2'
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
    channel: str = "stable",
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
    app_name = portable_templates.resolve_app_display_name(channel)
    win_ver = normalize_win32_version(safe_ver)
    src_posix = _escape_nsis_str(source_dir.as_posix())
    out_posix = _escape_nsis_str(output_exe.as_posix())
    mui_icon_lines = ""
    if icon_path is not None:
        ico_posix = _escape_nsis_str(icon_path.as_posix())
        mui_icon_lines = (
            f'!define MUI_ICON "{ico_posix}"\n!define MUI_UNICON "{ico_posix}"\n'
        )
    uninstall_license_lines = "\n".join(
        f'  Delete "$INSTDIR\\{name}"'
        for name in license_compliance.BUNDLED_LICENSE_FILES
    )

    return f"""; Auto-generated {app_name} Windows Setup Installer (NSIS MUI2)
Unicode true
!include "MUI2.nsh"

!define APP_NAME "{app_name}"
!define APP_VERSION "{safe_ver}"
!define UNINST_KEY "Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\{app_name}"

Name "${{APP_NAME}} ${{APP_VERSION}}"
OutFile "{out_posix}"
InstallDir "$LOCALAPPDATA\\Programs\\{app_name}"
InstallDirRegKey HKCU "${{UNINST_KEY}}" "InstallLocation"
RequestExecutionLevel user
SetCompressor /SOLID lzma

VIProductVersion "{win_ver}"
VIAddVersionKey "ProductName" "{app_name}"
VIAddVersionKey "FileDescription" "{app_name} Desktop Installer"
VIAddVersionKey "FileVersion" "{safe_ver}"
VIAddVersionKey "ProductVersion" "{safe_ver}"
VIAddVersionKey "CompanyName" "StepCOVNet"
VIAddVersionKey "LegalCopyright" "{license_compliance.LEGAL_COPYRIGHT}"

{mui_icon_lines}!define MUI_ABORTWARNING
!define MUI_WELCOMEPAGE_TITLE "{app_name} Setup"
!define MUI_WELCOMEPAGE_TEXT "Install {app_name} ${{APP_VERSION}} for your user account (no admin required).$\\r$\\n$\\r$\\nFirst launch installs an isolated Python 3.13 runtime (optional NVIDIA GPU acceleration can be enabled during setup or in Models)."
!define MUI_FINISHPAGE_RUN "$INSTDIR\\StepCOVNet.exe"
!define MUI_FINISHPAGE_RUN_TEXT "Launch {app_name}"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

Section "{app_name}" SecMain
  SetOutPath "$INSTDIR"
  File /r "{src_posix}/*"
  WriteUninstaller "$INSTDIR\\Uninstall.exe"

  CreateDirectory "$SMPROGRAMS\\{app_name}"
  CreateShortCut "$SMPROGRAMS\\{app_name}\\{app_name}.lnk" "$INSTDIR\\StepCOVNet.exe" "" "$INSTDIR\\StepCOVNet.exe" 0
  CreateShortCut "$SMPROGRAMS\\{app_name}\\{app_name} CLI.lnk" "$INSTDIR\\StepCOVNet CLI.bat" "" "$INSTDIR\\StepCOVNet.exe" 0
  CreateShortCut "$SMPROGRAMS\\{app_name}\\Uninstall {app_name}.lnk" "$INSTDIR\\Uninstall.exe" "" "$INSTDIR\\Uninstall.exe" 0
  CreateShortCut "$DESKTOP\\{app_name}.lnk" "$INSTDIR\\StepCOVNet.exe" "" "$INSTDIR\\StepCOVNet.exe" 0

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
  Delete "$DESKTOP\\{app_name}.lnk"
  Delete "$SMPROGRAMS\\{app_name}\\{app_name}.lnk"
  Delete "$SMPROGRAMS\\{app_name}\\{app_name} CLI.lnk"
  Delete "$SMPROGRAMS\\{app_name}\\Uninstall {app_name}.lnk"
  RMDir "$SMPROGRAMS\\{app_name}"

  Delete "$INSTDIR\\StepCOVNet.exe"
  Delete "$INSTDIR\\Launch StepCOVNet.bat"
  Delete "$INSTDIR\\StepCOVNet CLI.bat"
  Delete "$INSTDIR\\README-PORTABLE.txt"
{uninstall_license_lines}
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


def _validate_https_url(url: str, *, field_name: str) -> str:
    cleaned = str(url).strip()
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError(f"{field_name} must be a valid https:// URL, got {url!r}")
    return cleaned


def _scrub_secret(text: str, secret: str) -> str:
    return text.replace(secret, "***") if secret else text


def sign_windows_executable(
    exe_path: pathlib.Path,
    *,
    cert_path: pathlib.Path,
    cert_password: str,
    timestamp_url: str = DEFAULT_TIMESTAMP_URL,
    sign_tool_bin: str | None = None,
    app_name: str = "StepCOVNet",
    app_url: str = "https://stepcov.net",
) -> None:
    """Apply an Authenticode SHA-256 signature with RFC3161 timestamp to ``exe_path``.

    Supports ``osslsigncode`` (Linux/macOS CI runners) and Windows ``signtool``.
    With ``osslsigncode``, the PKCS#12 password is written to a ``0o600``
    temporary file (``-readpass``) so it never appears in process arguments.

    Args:
        exe_path: Target Windows PE executable to sign in place.
        cert_path: Path to the PKCS#12 (``.pfx`` / ``.p12``) code-signing certificate.
        cert_password: Password protecting ``cert_path``.
        timestamp_url: HTTPS RFC3161 timestamp server URL.
        sign_tool_bin: Optional explicit path to ``osslsigncode`` or ``signtool``.
        app_name: Human-readable publisher/application description embedded in signature.
        app_url: HTTPS informational URL embedded in signature metadata.

    Raises:
        FileNotFoundError: If ``exe_path``, ``cert_path``, or the signing tool is missing.
        ValueError: If ``timestamp_url`` or ``app_url`` is not ``https://``.
        RuntimeError: If signing fails or produces an invalid PE binary.
    """
    target = exe_path.resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Executable to sign not found: {target}")
    cert = cert_path.resolve()
    if not cert.is_file():
        raise FileNotFoundError(f"Code-signing certificate not found: {cert}")
    safe_ts_url = _validate_https_url(timestamp_url, field_name="timestamp_url")
    safe_app_url = _validate_https_url(app_url, field_name="app_url")

    tool = (
        sign_tool_bin
        or shutil.which("osslsigncode")
        or shutil.which("signtool")
        or shutil.which("signtool.exe")
    )
    if not tool:
        raise FileNotFoundError(
            "Neither osslsigncode nor signtool found on PATH. Install osslsigncode "
            "(`apt-get install osslsigncode`) or Windows SDK signtool to sign .exe binaries."
        )

    tool_name = pathlib.Path(tool).name.lower()
    if "signtool" in tool_name:
        cmd = [
            tool,
            "sign",
            "/fd",
            "SHA256",
            "/f",
            str(cert),
        ]
        if cert_password:
            cmd.extend(["/p", cert_password])
        cmd.extend(
            [
                "/tr",
                safe_ts_url,
                "/td",
                "SHA256",
                "/d",
                app_name,
                "/du",
                safe_app_url,
                str(target),
            ]
        )
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_SIGN_TIMEOUT_SEC,
            check=False,
        )
        if res.returncode != 0:
            stdout = _scrub_secret(res.stdout, cert_password)
            stderr = _scrub_secret(res.stderr, cert_password)
            raise RuntimeError(
                f"signtool failed for {target.name} (exit {res.returncode}):\n"
                f"stdout: {stdout}\nstderr: {stderr}"
            )
        if not target.is_file() or target.read_bytes()[:2] != _PE_MAGIC:
            raise RuntimeError(f"Expected valid signed Win32 PE binary at {target}")
        return

    with tempfile.TemporaryDirectory(prefix="stepcovnet_sign_") as tmp:
        tmp_p = pathlib.Path(tmp)
        pass_file = tmp_p / "cert.pass"
        pass_fd = os.open(str(pass_file), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(pass_fd, "w", encoding="utf-8") as fh:
            fh.write(cert_password)
        signed_out = tmp_p / target.name
        cmd = [
            tool,
            "sign",
            "-pkcs12",
            str(cert),
            "-readpass",
            str(pass_file),
            "-h",
            "sha256",
            "-n",
            app_name,
            "-i",
            safe_app_url,
            "-ts",
            safe_ts_url,
            "-in",
            str(target),
            "-out",
            str(signed_out),
        ]
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_SIGN_TIMEOUT_SEC,
            check=False,
        )
        if res.returncode != 0:
            stdout = _scrub_secret(res.stdout, cert_password)
            stderr = _scrub_secret(res.stderr, cert_password)
            raise RuntimeError(
                f"osslsigncode failed for {target.name} (exit {res.returncode}):\n"
                f"stdout: {stdout}\nstderr: {stderr}"
            )
        if not signed_out.is_file() or signed_out.read_bytes()[:2] != _PE_MAGIC:
            raise RuntimeError(f"Expected valid signed Win32 PE binary at {signed_out}")
        shutil.copy2(signed_out, target)


def build_windows_launcher(
    *,
    output_dir: pathlib.Path,
    version: str,
    stamp_id: str,
    icon_path: pathlib.Path | None = None,
    makensis_bin: str | None = None,
    sign_cert_path: pathlib.Path | None = None,
    sign_cert_password: str = "",
    timestamp_url: str = DEFAULT_TIMESTAMP_URL,
    sign_tool_bin: str | None = None,
    msix_mode: bool = False,
    channel: str = "stable",
) -> pathlib.Path:
    """Compile the standalone ``StepCOVNet.exe`` native launcher stub.

    Supports both standalone NSIS/external-signing workflows and Microsoft Store
    MSIX packaging (``msix_mode=True``, where writable runtime/model data lives
    under ``%LocalAppData%\\StepCOVNet`` instead of read-only ``WindowsApps``).

    Args:
        output_dir: Destination directory for ``StepCOVNet.exe``.
        version: Package version string.
        stamp_id: Deterministic bundle stamp string verified by ``StepCOVNet.exe``.
        icon_path: Optional ``.ico`` file embedded in ``StepCOVNet.exe``.
        makensis_bin: Optional explicit path to the ``makensis`` executable.
        sign_cert_path: Optional PKCS#12 ``.pfx`` certificate for local signing.
        sign_cert_password: Password for ``sign_cert_path``.
        timestamp_url: HTTPS RFC3161 timestamp server URL when signing.
        sign_tool_bin: Optional explicit path to ``osslsigncode`` or ``signtool``.
        msix_mode: When ``True``, emit MSIX-safe ``%LocalAppData%\\StepCOVNet``
            writable runtime paths.

    Returns:
        Path to the compiled ``StepCOVNet.exe``.

    Raises:
        FileNotFoundError: If ``icon_path`` or ``makensis`` is missing.
        RuntimeError: If ``makensis`` or signing fails or produces an invalid binary.
    """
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
    app_name = portable_templates.resolve_app_display_name(channel)
    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    launcher_exe = out_dir / "StepCOVNet.exe"

    with tempfile.TemporaryDirectory(prefix="stepcovnet_nsis_launcher_") as tmp:
        launcher_nsi = pathlib.Path(tmp) / "launcher.nsi"
        launcher_nsi.write_text(
            render_windows_exe_launcher_nsi(
                version=safe_ver,
                stamp_id=safe_stamp,
                output_exe=launcher_exe,
                icon_path=resolved_icon,
                msix_mode=msix_mode,
                channel=channel,
            ),
            encoding="utf-8",
        )
        _run_makensis(makensis_exe, launcher_nsi)

    if not launcher_exe.is_file() or launcher_exe.read_bytes()[:2] != _PE_MAGIC:
        raise RuntimeError(f"Expected valid Win32 PE launcher at {launcher_exe}")
    if sign_cert_path is not None:
        sign_windows_executable(
            launcher_exe,
            cert_path=sign_cert_path,
            cert_password=sign_cert_password,
            timestamp_url=timestamp_url,
            sign_tool_bin=sign_tool_bin,
            app_name=app_name,
        )
    return launcher_exe


def build_windows_installer(
    *,
    staging_dir: pathlib.Path,
    output_dir: pathlib.Path,
    version: str,
    stamp_id: str,
    icon_path: pathlib.Path | None = None,
    makensis_bin: str | None = None,
    sign_cert_path: pathlib.Path | None = None,
    sign_cert_password: str = "",
    timestamp_url: str = DEFAULT_TIMESTAMP_URL,
    sign_tool_bin: str | None = None,
    prebuilt_launcher_exe: pathlib.Path | None = None,
    channel: str = "stable",
) -> WindowsInstallerResult:
    """Compile ``StepCOVNet-Setup-<version>-windows-x64.exe`` from a staged bundle.

    Copies ``staging_dir`` into an isolated temporary workspace, compiles (or
    copies ``prebuilt_launcher_exe`` for) the native ``StepCOVNet.exe`` launcher
    stub inside it, then builds (and optionally signs) the compressed NSIS
    Modern UI 2 installer ``.exe`` and companion ``.exe.sha256`` into
    ``output_dir``.

    Args:
        staging_dir: Unpacked Windows portable bundle directory.
        output_dir: Destination directory for the setup ``.exe`` and ``.sha256``.
        version: Package version string.
        stamp_id: Deterministic bundle stamp string verified by ``StepCOVNet.exe``.
        icon_path: Optional ``.ico`` file embedded in both binaries.
        makensis_bin: Optional explicit path to the ``makensis`` executable.
        sign_cert_path: Optional PKCS#12 ``.pfx`` certificate for Authenticode signing.
        sign_cert_password: Password for ``sign_cert_path``.
        timestamp_url: HTTPS RFC3161 timestamp server URL when signing.
        sign_tool_bin: Optional explicit path to ``osslsigncode`` or ``signtool``.
        prebuilt_launcher_exe: Optional pre-built (e.g. externally signed)
            ``StepCOVNet.exe`` binary to pack instead of compiling a new one.

    Returns:
        :class:`WindowsInstallerResult` with installer path, SHA-256, and size.

    Raises:
        FileNotFoundError: If ``staging_dir``, ``icon_path``, ``makensis``,
            ``prebuilt_launcher_exe``, or the signing certificate/tool is missing.
        RuntimeError: If ``makensis`` or signing fails or produces an invalid executable.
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

    resolved_prebuilt: pathlib.Path | None = None
    if prebuilt_launcher_exe is not None:
        cand_launcher = prebuilt_launcher_exe.resolve()
        if not cand_launcher.is_file():
            raise FileNotFoundError(f"Prebuilt launcher not found: {cand_launcher}")
        if cand_launcher.read_bytes()[:2] != _PE_MAGIC:
            raise RuntimeError(f"Expected valid Win32 PE launcher at {cand_launcher}")
        resolved_prebuilt = cand_launcher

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
    app_name = portable_templates.resolve_app_display_name(channel)
    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    installer_path = out_dir / f"StepCOVNet-Setup-{safe_ver}-windows-x64.exe"

    with tempfile.TemporaryDirectory(prefix="stepcovnet_nsis_") as tmp:
        tmp_p = pathlib.Path(tmp)
        payload_dir = tmp_p / "payload"
        shutil.copytree(src_dir, payload_dir)

        if resolved_prebuilt is not None:
            shutil.copy2(resolved_prebuilt, payload_dir / "StepCOVNet.exe")
        else:
            build_windows_launcher(
                output_dir=payload_dir,
                version=safe_ver,
                stamp_id=safe_stamp,
                icon_path=resolved_icon,
                makensis_bin=makensis_exe,
                sign_cert_path=sign_cert_path,
                sign_cert_password=sign_cert_password,
                timestamp_url=timestamp_url,
                sign_tool_bin=sign_tool_bin,
                channel=channel,
            )

        setup_nsi = tmp_p / "setup.nsi"
        setup_nsi.write_text(
            render_windows_setup_nsi(
                version=safe_ver,
                source_dir=payload_dir,
                output_exe=installer_path,
                icon_path=resolved_icon,
                channel=channel,
            ),
            encoding="utf-8",
        )
        _run_makensis(makensis_exe, setup_nsi)

    if not installer_path.is_file() or installer_path.read_bytes()[:2] != _PE_MAGIC:
        raise RuntimeError(f"Expected valid Win32 PE installer at {installer_path}")

    if sign_cert_path is not None:
        sign_windows_executable(
            installer_path,
            cert_path=sign_cert_path,
            cert_password=sign_cert_password,
            timestamp_url=timestamp_url,
            sign_tool_bin=sign_tool_bin,
            app_name=f"{app_name} Setup {safe_ver}",
        )

    sha256_path, digest = write_installer_sha256(installer_path)
    return WindowsInstallerResult(
        installer_path=installer_path,
        sha256_path=sha256_path,
        installer_sha256=digest,
        installer_size_bytes=installer_path.stat().st_size,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``tools.release.windows_installer``.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        description="Compile a native Windows NSIS .exe installer from a staged portable bundle."
    )
    parser.add_argument(
        "--staging-dir",
        default=None,
        help="Path to the unpacked Windows portable bundle staging directory.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for StepCOVNet.exe or StepCOVNet-Setup-<version>-windows-x64.exe.",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="StepCOVNet version string (e.g. 2.1.0).",
    )
    parser.add_argument(
        "--stamp-id",
        default=None,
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
    parser.add_argument(
        "--sign-cert",
        default=None,
        help=(
            "Optional PKCS#12 (.pfx/.p12) Authenticode signing certificate path "
            f"(reads password from ${SIGN_CERT_PASSWORD_ENV_VAR})."
        ),
    )
    parser.add_argument(
        "--timestamp-url",
        default=DEFAULT_TIMESTAMP_URL,
        help=f"HTTPS RFC3161 timestamp server URL (default: {DEFAULT_TIMESTAMP_URL}).",
    )
    parser.add_argument(
        "--sign-tool",
        default=None,
        help="Optional explicit path to osslsigncode or signtool.",
    )
    parser.add_argument(
        "--launcher-only",
        action="store_true",
        help="Compile only StepCOVNet.exe into --output-dir (for MSIX or external signing).",
    )
    parser.add_argument(
        "--msix-mode",
        action="store_true",
        help="With --launcher-only, emit MSIX-safe %%LocalAppData%%\\StepCOVNet data paths.",
    )
    parser.add_argument(
        "--prebuilt-launcher",
        default=None,
        help="Path to a pre-built (e.g. externally signed) StepCOVNet.exe to pack into setup.",
    )
    parser.add_argument(
        "--rehash-installer",
        default=None,
        help="Validate an existing (e.g. externally signed) setup .exe and rewrite its .sha256.",
    )
    parser.add_argument(
        "--channel",
        default="stable",
        choices=("stable", "nightly"),
        help="Release channel ('nightly' brands app, shortcuts, install dir, and Uninstall entry as StepCOVNet Nightly).",
    )
    parser.add_argument(
        "--require-signed",
        action="store_true",
        help="With --rehash-installer, fail unless the .exe has an Authenticode signature table.",
    )
    return parser


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for compiling or hashing the Windows ``.exe`` installer."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.rehash_installer:
        target = pathlib.Path(args.rehash_installer)
        sha_path, digest = write_installer_sha256(
            target, require_signed=bool(args.require_signed)
        )
        print(
            f"[windows_installer] Verified {target.name} "
            f"(sha256={digest[:16]}..., file={sha_path.name})"
        )
        return 0

    if not args.output_dir or not args.version or not args.stamp_id:
        parser.error("--output-dir, --version, and --stamp-id are required.")

    if args.launcher_only:
        launcher = build_windows_launcher(
            output_dir=pathlib.Path(args.output_dir),
            version=str(args.version),
            stamp_id=str(args.stamp_id),
            icon_path=pathlib.Path(args.icon) if args.icon else None,
            makensis_bin=str(args.makensis) if args.makensis else None,
            sign_cert_path=pathlib.Path(args.sign_cert) if args.sign_cert else None,
            sign_cert_password=os.environ.get(SIGN_CERT_PASSWORD_ENV_VAR, ""),
            timestamp_url=str(args.timestamp_url),
            sign_tool_bin=str(args.sign_tool) if args.sign_tool else None,
            msix_mode=bool(args.msix_mode),
            channel=str(args.channel),
        )
        print(f"[windows_installer] Built launcher {launcher.name}")
        return 0

    if not args.staging_dir:
        parser.error("--staging-dir is required unless --launcher-only is set.")

    result = build_windows_installer(
        staging_dir=pathlib.Path(args.staging_dir),
        output_dir=pathlib.Path(args.output_dir),
        version=str(args.version),
        stamp_id=str(args.stamp_id),
        icon_path=pathlib.Path(args.icon) if args.icon else None,
        makensis_bin=str(args.makensis) if args.makensis else None,
        sign_cert_path=pathlib.Path(args.sign_cert) if args.sign_cert else None,
        sign_cert_password=os.environ.get(SIGN_CERT_PASSWORD_ENV_VAR, ""),
        timestamp_url=str(args.timestamp_url),
        sign_tool_bin=str(args.sign_tool) if args.sign_tool else None,
        prebuilt_launcher_exe=(
            pathlib.Path(args.prebuilt_launcher) if args.prebuilt_launcher else None
        ),
        channel=str(args.channel),
    )
    size_mb = result.installer_size_bytes / (1024 * 1024)
    print(
        f"[windows_installer] Built {result.installer_path.name} "
        f"({size_mb:.2f} MiB, sha256={result.installer_sha256[:16]}...)"
    )
    return 0


__all__ = [
    "DEFAULT_TIMESTAMP_URL",
    "SIGN_CERT_PASSWORD_ENV_VAR",
    "WindowsInstallerResult",
    "build_parser",
    "build_windows_installer",
    "build_windows_launcher",
    "has_authenticode_signature",
    "main",
    "normalize_win32_version",
    "render_windows_exe_launcher_nsi",
    "render_windows_setup_nsi",
    "sign_windows_executable",
    "write_installer_sha256",
]


if __name__ == "__main__":
    raise SystemExit(main())
