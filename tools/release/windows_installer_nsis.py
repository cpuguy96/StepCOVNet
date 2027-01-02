"""Windows NSIS launcher and Modern UI 2 setup script templates."""

from __future__ import annotations

import pathlib
import re

from tools.release import license_compliance, portable_templates

_VERSION_DIGITS_RE = re.compile(r"\d+")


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


def escape_nsis_str(value: str) -> str:
    """Escape a literal value for inclusion inside double-quoted NSIS strings.

    Args:
        value: Raw string value to embed in an NSIS script directive.

    Returns:
        NSIS-safe escaped string with ``$``, ``"``, and line breaks sanitized.
    """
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
        channel: Release channel (``"stable"`` or ``"nightly"``).

    Returns:
        NSIS script source string.
    """
    safe_ver = portable_templates.validate_template_token(version, field_name="version")
    safe_stamp = portable_templates.validate_template_token(
        stamp_id, field_name="stamp_id"
    )
    app_name = portable_templates.resolve_app_display_name(channel)
    win_ver = normalize_win32_version(safe_ver)
    out_posix = escape_nsis_str(output_exe.as_posix())
    icon_line = (
        f'Icon "{escape_nsis_str(icon_path.as_posix())}"\n'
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
        channel: Release channel (``"stable"`` or ``"nightly"``).

    Returns:
        NSIS Modern UI 2 script source string.
    """
    safe_ver = portable_templates.validate_template_token(version, field_name="version")
    app_name = portable_templates.resolve_app_display_name(channel)
    win_ver = normalize_win32_version(safe_ver)
    src_posix = escape_nsis_str(source_dir.as_posix())
    out_posix = escape_nsis_str(output_exe.as_posix())
    mui_icon_lines = ""
    if icon_path is not None:
        ico_posix = escape_nsis_str(icon_path.as_posix())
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


__all__ = [
    "escape_nsis_str",
    "normalize_win32_version",
    "render_windows_exe_launcher_nsi",
    "render_windows_setup_nsi",
]
