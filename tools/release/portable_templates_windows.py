"""Windows batch launcher and CLI wrapper templates for portable bundles."""

from __future__ import annotations

from tools.release import portable_templates_common


def render_windows_launcher(
    *,
    wheel_filename: str,
    python_version: str,
    stamp_id: str,
    uv_version: str,
    default_preset: str,
    uv_archive_sha256: str = "",
) -> str:
    """Render ``Launch StepCOVNet.bat`` for Windows portable ``uv`` bundles.

    Uses flat ``if ... goto`` control flow (never parse-time ``%VAR%`` expansion
    inside parenthesized blocks), preserves drive roots like ``E:\\``, and
    reads ``$env:APP_ROOT`` inside PowerShell so apostrophes in folder paths
    never break fallback ``uv`` downloads.

    Args:
        wheel_filename: Filename of the bundled StepCOVNet ``.whl`` under ``app/``.
        python_version: Python minor version installed via ``uv`` (e.g. ``"3.13"``).
        stamp_id: Deterministic bundle version + wheel digest stamp string.
        uv_version: Pinned ``uv`` release version used if ``bin\\uv.exe`` is fetched.
        default_preset: Default generation preset label shown in setup logs.
        uv_archive_sha256: Optional 64-char hex SHA-256 of the Windows ``uv`` zip.

    Returns:
        Windows batch script source text (LF; convert to CRLF when writing).

    Raises:
        ValueError: If any token contains unsafe characters or ``uv_archive_sha256``
            is not empty or a 64-character hex digest.
    """
    wheel = portable_templates_common.validate_template_token(
        wheel_filename, field_name="wheel_filename"
    )
    py_ver = portable_templates_common.validate_template_token(
        python_version, field_name="python_version"
    )
    stamp = portable_templates_common.validate_template_token(
        stamp_id, field_name="stamp_id"
    )
    expected_req = portable_templates_common.extract_stamp_req_hash(stamp)
    uv_ver = portable_templates_common.validate_template_token(
        uv_version, field_name="uv_version"
    )
    portable_templates_common.validate_template_token(
        default_preset, field_name="default_preset"
    )
    uv_sha = portable_templates_common.validate_optional_sha256(uv_archive_sha256)

    ps_hash_check = (
        f"$h=(Get-FileHash -Path $zip -Algorithm SHA256).Hash.ToLowerInvariant(); "
        f"if($h -ne '{uv_sha}'){{ throw ('uv zip SHA-256 mismatch: ' + $h) }}; "
        if uv_sha
        else ""
    )

    return f"""@echo off
setlocal EnableExtensions

rem Resolve portable bundle root (preserve drive root like E:\\ while stripping trailing \\ elsewhere)
set "BUNDLE_ROOT=%~dp0"
if not "%BUNDLE_ROOT:~3%"=="" if "%BUNDLE_ROOT:~-1%"=="\\" set "BUNDLE_ROOT=%BUNDLE_ROOT:~0,-1%"
set "BUNDLE_ROOT_NORM=%BUNDLE_ROOT%"
if "%BUNDLE_ROOT_NORM:~-1%"=="\\" set "BUNDLE_ROOT_NORM=%BUNDLE_ROOT_NORM:~0,-1%"
set "APP_ROOT=%STEPCOVNET_APP_ROOT%"
if "%APP_ROOT%"=="" set "APP_ROOT=%BUNDLE_ROOT%"
if not "%APP_ROOT:~3%"=="" if "%APP_ROOT:~-1%"=="\\" set "APP_ROOT=%APP_ROOT:~0,-1%"
set "APP_ROOT_NORM=%APP_ROOT%"
if "%APP_ROOT_NORM:~-1%"=="\\" set "APP_ROOT_NORM=%APP_ROOT_NORM:~0,-1%"
if not exist "%APP_ROOT_NORM%" mkdir "%APP_ROOT_NORM%"

rem Keep every Python, uv, Hugging Face, Torch, and StepCOVNet file inside this folder
set "STEPCOVNET_APP_ROOT=%APP_ROOT%"
set "STEPCOVNET_BUNDLE_ROOT=%BUNDLE_ROOT%"
set "STEPCOVNET_CACHE_DIR=%APP_ROOT_NORM%\\cache"
set "STEPCOVNET_MODELS_BASE_DIR=%APP_ROOT%"
set "STEPCOVNET_PRESETS_DIR=%BUNDLE_ROOT_NORM%\\app\\configs\\generation"
if exist "%APP_ROOT_NORM%\\app\\configs\\generation" set "STEPCOVNET_PRESETS_DIR=%APP_ROOT_NORM%\\app\\configs\\generation"
set "HF_HOME=%APP_ROOT_NORM%\\cache\\hf_cache"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
set "TORCH_HOME=%APP_ROOT_NORM%\\cache\\torch_cache"
set "STEPCOVNET_MERT_CACHE_DIR=%APP_ROOT_NORM%\\cache\\mert_cache"
set "UV_PYTHON_INSTALL_DIR=%APP_ROOT_NORM%\\python"
set "UV_CACHE_DIR=%APP_ROOT_NORM%\\cache\\uv_cache"

set "TORCH_BACKEND=%STEPCOVNET_TORCH_BACKEND%"
set "EXPLICIT_BACKEND=0"
set "OFFLINE_REQUESTED=0"
if not "%TORCH_BACKEND%"=="" set "EXPLICIT_BACKEND=1"
if "%TORCH_BACKEND%"=="" set "TORCH_BACKEND=online"
set "FORCE_REINSTALL=0"
set "CONSOLE_MODE=0"
set "EXTRA_ARGS="

:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="--online" (
    set "TORCH_BACKEND=online"
    set "EXPLICIT_BACKEND=1"
    set "OFFLINE_REQUESTED=0"
    shift
    goto parse_args
)
if /I "%~1"=="--offline" (
    set "TORCH_BACKEND=cpu"
    set "EXPLICIT_BACKEND=1"
    set "OFFLINE_REQUESTED=1"
    shift
    goto parse_args
)
if /I "%~1"=="--cpu" (
    set "TORCH_BACKEND=cpu"
    set "EXPLICIT_BACKEND=1"
    set "OFFLINE_REQUESTED=0"
    shift
    goto parse_args
)
if /I "%~1"=="--gpu" (
    set "TORCH_BACKEND=auto"
    set "EXPLICIT_BACKEND=1"
    set "OFFLINE_REQUESTED=0"
    shift
    goto parse_args
)
if /I "%~1"=="--reinstall" (
    set "FORCE_REINSTALL=1"
    shift
    goto parse_args
)
if /I "%~1"=="--console" (
    set "CONSOLE_MODE=1"
    shift
    goto parse_args
)
if /I "%~1"=="--check" (
    set "CONSOLE_MODE=1"
    set "EXTRA_ARGS=%EXTRA_ARGS% --check"
    shift
    goto parse_args
)
if /I "%~1"=="--no-gui" (
    set "CONSOLE_MODE=1"
    set "EXTRA_ARGS=%EXTRA_ARGS% --no-gui"
    shift
    goto parse_args
)
if /I "%~1"=="--download-preset" (
    set "CONSOLE_MODE=1"
    set "EXTRA_ARGS=%EXTRA_ARGS% --download-preset"
    shift
    goto parse_args
)
set "EXTRA_ARGS=%EXTRA_ARGS% %1"
shift
goto parse_args

:args_done
set "STAMP_FILE=%APP_ROOT_NORM%\\.venv\\.stepcovnet-stamp"
set "VENV_PY=%APP_ROOT_NORM%\\.venv\\Scripts\\python.exe"
set "VENV_PYW=%APP_ROOT_NORM%\\.venv\\Scripts\\pythonw.exe"
set "CURRENT_STAMP="
set "OLD_PY="
set "OLD_REQ="
set "OLD_BACKEND="
if exist "%STAMP_FILE%" set /p CURRENT_STAMP=<"%STAMP_FILE%"
if "%CURRENT_STAMP%"=="" goto backend_resolved
for /f "tokens=1-6 delims=_" %%A in ("%CURRENT_STAMP%") do (
    if "%%F"=="" if not "%%E"=="" (
        set "OLD_PY=%%B"
        set "OLD_REQ=%%D"
        set "OLD_BACKEND=%%E"
    )
)
if not "%OLD_PY%"=="" if /I not "%OLD_PY:~0,2%"=="py" (
    set "OLD_PY="
    set "OLD_REQ="
    set "OLD_BACKEND="
)
if "%OLD_BACKEND%"=="" if /I "%CURRENT_STAMP:~0,{len(stamp) + 1}%"=="{stamp}_" (
    set "OLD_BACKEND=%CURRENT_STAMP:~{len(stamp) + 1}%"
)
if "%OFFLINE_REQUESTED%"=="1" if "%FORCE_REINSTALL%"=="0" if not "%OLD_BACKEND%"=="" if /I not "%OLD_BACKEND%"=="online" set "TORCH_BACKEND=%OLD_BACKEND%"
if "%EXPLICIT_BACKEND%"=="0" if "%FORCE_REINSTALL%"=="0" if not "%OLD_BACKEND%"=="" set "TORCH_BACKEND=%OLD_BACKEND%"
:backend_resolved
set "EXPECTED_STAMP={stamp}_%TORCH_BACKEND%"
set "EXPECTED_REQ={expected_req}"
set "NEED_SETUP=0"
set "UPDATE_MODE=full"

if "%FORCE_REINSTALL%"=="1" set "NEED_SETUP=1"
if not exist "%VENV_PY%" set "NEED_SETUP=1"
if not exist "%STAMP_FILE%" set "NEED_SETUP=1"
if not "%NEED_SETUP%"=="0" goto after_stamp_check

if not "%CURRENT_STAMP%"=="%EXPECTED_STAMP%" set "NEED_SETUP=1"

:after_stamp_check
if not "%NEED_SETUP%"=="1" goto launch_app

if "%FORCE_REINSTALL%"=="1" goto announce_full_setup
if not exist "%VENV_PY%" goto announce_full_setup
if /I not "%OLD_PY%"=="py{py_ver}" goto announce_full_setup
if /I "%OLD_BACKEND%"=="online" if /I not "%TORCH_BACKEND%"=="online" (
    set "UPDATE_MODE=deps"
    echo [StepCOVNet] Installing Offline AI engine ^(%TORCH_BACKEND%^) into existing runtime...
    goto run_uv_setup
)
if /I not "%OLD_BACKEND%"=="%TORCH_BACKEND%" goto announce_full_setup
if not "%EXPECTED_REQ%"=="" if /I "%OLD_REQ%"=="%EXPECTED_REQ%" (
    set "UPDATE_MODE=wheel"
    echo [StepCOVNet] Applying app update ^(keeping existing Python {py_ver} and %TORCH_BACKEND% runtime^)...
    goto run_uv_setup
)
set "UPDATE_MODE=deps"
echo [StepCOVNet] Updating packages ^(keeping existing Python {py_ver} and %TORCH_BACKEND% runtime^)...
goto run_uv_setup

:announce_full_setup
echo.
echo ============================================================================
echo   StepCOVNet Portable Setup (one-time per machine)
echo   - Installs lightweight Online desktop shell (~50 MB) by default
echo   - Upgrade to Offline AI engine (CPU or NVIDIA CUDA) anytime inside Models
echo   - Pass --offline / --cpu / --gpu to install local PyTorch right away
echo   - Future app updates apply in seconds without re-downloading dependencies
echo ============================================================================
echo.

if /I not "%TORCH_BACKEND%"=="auto" goto announce_explicit_backend
where nvidia-smi >nul 2>&1
if errorlevel 1 goto announce_cpu_backend
echo [StepCOVNet] NVIDIA GPU detected -- uv will install CUDA-enabled PyTorch.
goto run_uv_setup

:announce_cpu_backend
echo [StepCOVNet] No NVIDIA GPU detected -- uv will install CPU PyTorch.
goto run_uv_setup

:announce_explicit_backend
echo [StepCOVNet] Using explicit PyTorch backend: %TORCH_BACKEND%

:run_uv_setup
if /I "%BUNDLE_ROOT_NORM%"=="%APP_ROOT_NORM%" goto resolve_uv
if exist "%BUNDLE_ROOT_NORM%\\app" xcopy "%BUNDLE_ROOT_NORM%\\app" "%APP_ROOT_NORM%\\app\\" /E /I /Y /Q >nul
if exist "%BUNDLE_ROOT_NORM%\\resources" xcopy "%BUNDLE_ROOT_NORM%\\resources" "%APP_ROOT_NORM%\\resources\\" /E /I /Y /Q >nul
if not exist "%BUNDLE_ROOT_NORM%\\bin\\uv.exe" goto resolve_uv
if not exist "%APP_ROOT_NORM%\\bin" mkdir "%APP_ROOT_NORM%\\bin"
copy /Y "%BUNDLE_ROOT_NORM%\\bin\\uv.exe" "%APP_ROOT_NORM%\\bin\\uv.exe" >nul

:resolve_uv
set "UV_BIN=%APP_ROOT_NORM%\\bin\\uv.exe"
if exist "%UV_BIN%" goto uv_ready
if /I not "%BUNDLE_ROOT_NORM%"=="%APP_ROOT_NORM%" goto uv_check_path
set "UV_BIN=%BUNDLE_ROOT_NORM%\\bin\\uv.exe"
if exist "%UV_BIN%" goto uv_ready
:uv_check_path
for /f "delims=" %%I in ('where uv.exe 2^>nul') do (
    if not exist "%UV_BIN%" set "UV_BIN=%%I"
)
if exist "%UV_BIN%" goto uv_ready

echo [StepCOVNet] Bundled uv.exe not found. Downloading uv {uv_ver}...
if not exist "%APP_ROOT_NORM%\\bin" mkdir "%APP_ROOT_NORM%\\bin"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; " ^
  "[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; " ^
  "$binDir=Join-Path $env:APP_ROOT_NORM 'bin'; " ^
  "$zip=Join-Path ([System.IO.Path]::GetTempPath()) ('stepcovnet-uv-' + [guid]::NewGuid().ToString('N') + '.zip'); " ^
  "try {{ " ^
  "Invoke-WebRequest -Uri 'https://github.com/astral-sh/uv/releases/download/{uv_ver}/uv-x86_64-pc-windows-msvc.zip' -OutFile $zip; " ^
  "{ps_hash_check}" ^
  "Expand-Archive -Path $zip -DestinationPath $binDir -Force " ^
  "}} finally {{ Remove-Item -Path $zip -Force -ErrorAction SilentlyContinue }}"
if errorlevel 1 (
    echo [StepCOVNet] Failed to download uv. Check your internet connection and retry.
    pause
    exit /b 1
)
set "UV_BIN=%APP_ROOT_NORM%\\bin\\uv.exe"
if not exist "%UV_BIN%" (
    echo [StepCOVNet] uv.exe was not found after extraction.
    pause
    exit /b 1
)

:uv_ready
set "REQ_PATH=%APP_ROOT_NORM%\\app\\requirements-desktop.txt"
if not exist "%REQ_PATH%" set "REQ_PATH=%BUNDLE_ROOT_NORM%\\app\\requirements-desktop.txt"
set "ONLINE_REQ_PATH=%APP_ROOT_NORM%\\app\\requirements-desktop-online.txt"
if not exist "%ONLINE_REQ_PATH%" set "ONLINE_REQ_PATH=%BUNDLE_ROOT_NORM%\\app\\requirements-desktop-online.txt"
set "USE_ONLINE_REQ=0"
if /I "%TORCH_BACKEND%"=="online" if exist "%ONLINE_REQ_PATH%" set "USE_ONLINE_REQ=1"
set "WHEEL_PATH=%APP_ROOT_NORM%\\app\\{wheel}"
if not exist "%WHEEL_PATH%" set "WHEEL_PATH=%BUNDLE_ROOT_NORM%\\app\\{wheel}"

if /I "%UPDATE_MODE%"=="wheel" goto fast_wheel_update
if /I "%UPDATE_MODE%"=="deps" goto fast_deps_update
goto full_uv_setup

:fast_wheel_update
"%UV_BIN%" pip install --python "%VENV_PY%" --no-deps --force-reinstall "%WHEEL_PATH%"
if errorlevel 1 (
    echo [StepCOVNet] Fast update failed; rebuilding local environment...
    goto full_uv_setup
)
goto setup_finish

:fast_deps_update
if "%USE_ONLINE_REQ%"=="1" (
    "%UV_BIN%" pip install --python "%VENV_PY%" -r "%ONLINE_REQ_PATH%"
) else (
    "%UV_BIN%" pip install --python "%VENV_PY%" --torch-backend "%TORCH_BACKEND%" -r "%REQ_PATH%"
)
if errorlevel 1 (
    echo [StepCOVNet] Incremental package update failed; rebuilding local environment...
    goto full_uv_setup
)
"%UV_BIN%" pip install --python "%VENV_PY%" --no-deps --force-reinstall "%WHEEL_PATH%"
if errorlevel 1 (
    echo [StepCOVNet] Fast update failed; rebuilding local environment...
    goto full_uv_setup
)
goto setup_finish

:full_uv_setup
echo [1/4] Installing isolated Python {py_ver}...
"%UV_BIN%" python install {py_ver}
if errorlevel 1 goto setup_error

echo [2/4] Creating local virtual environment (.venv)...
"%UV_BIN%" venv "%APP_ROOT_NORM%\\.venv" --python {py_ver} --clear
if errorlevel 1 goto setup_error

if "%USE_ONLINE_REQ%"=="1" (
    echo [3/4] Installing lightweight Online desktop shell...
    "%UV_BIN%" pip install --python "%VENV_PY%" -r "%ONLINE_REQ_PATH%"
) else (
    echo [3/4] Installing PyTorch ^(%TORCH_BACKEND%^) and desktop inference packages...
    "%UV_BIN%" pip install --python "%VENV_PY%" --torch-backend "%TORCH_BACKEND%" -r "%REQ_PATH%"
)
if errorlevel 1 goto setup_error

echo [4/4] Installing StepCOVNet package...
"%UV_BIN%" pip install --python "%VENV_PY%" --no-deps --force-reinstall "%WHEEL_PATH%"
if errorlevel 1 goto setup_error

:setup_finish
> "%STAMP_FILE%" echo %EXPECTED_STAMP%
if exist "%APP_ROOT_NORM%\\cache\\uv_cache" rmdir /S /Q "%APP_ROOT_NORM%\\cache\\uv_cache" >nul 2>&1
echo.
echo [StepCOVNet] Ready! Launching StepCOVNet...

:launch_app
if not "%CONSOLE_MODE%"=="1" goto launch_gui
"%VENV_PY%" -m stepcovnet.desktop.launch --app-root "%APP_ROOT%" %EXTRA_ARGS%
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
exit /b %RC%

:launch_gui
if /I not "%BUNDLE_ROOT_NORM%"=="%APP_ROOT_NORM%" goto launch_gui_ps
if exist "%BUNDLE_ROOT_NORM%\\StepCOVNet.exe" (
    start "" "%BUNDLE_ROOT_NORM%\\StepCOVNet.exe" %EXTRA_ARGS%
    exit /b 0
)
if exist "%APP_ROOT_NORM%\\StepCOVNet.exe" (
    start "" "%APP_ROOT_NORM%\\StepCOVNet.exe" %EXTRA_ARGS%
    exit /b 0
)

:launch_gui_ps

powershell -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -Command ^
  "$root=$env:APP_ROOT_NORM; $extra=$env:EXTRA_ARGS; " ^
  "$py=Join-Path $root '.venv\\Scripts\\python.exe'; " ^
  "$psi=New-Object System.Diagnostics.ProcessStartInfo; " ^
  "$psi.WorkingDirectory=$root; $psi.UseShellExecute=$false; $psi.CreateNoWindow=$true; " ^
  "$psi.FileName=$py; $psi.Arguments=('-m stepcovnet.desktop.launch --app-root \"' + $root + '\\.\" ' + $extra).Trim(); " ^
  "[void][System.Diagnostics.Process]::Start($psi)"
exit /b 0

:setup_error
set "SETUP_RC=%ERRORLEVEL%"
echo.
echo [StepCOVNet] Setup failed (exit code %SETUP_RC%).
echo Tip: Retry with "Launch StepCOVNet.bat --cpu" to force CPU PyTorch.
pause
exit /b %SETUP_RC%
"""


def render_windows_cli_wrapper() -> str:
    """Render ``StepCOVNet CLI.bat`` for Windows portable bundles.

    Returns:
        Windows batch CLI wrapper script text (LF; convert to CRLF when writing).
    """
    return """@echo off
setlocal EnableExtensions

set "APP_ROOT=%~dp0"
if not "%APP_ROOT:~3%"=="" if "%APP_ROOT:~-1%"=="\\" set "APP_ROOT=%APP_ROOT:~0,-1%"
set "APP_ROOT_NORM=%APP_ROOT%"
if "%APP_ROOT_NORM:~-1%"=="\\" set "APP_ROOT_NORM=%APP_ROOT_NORM:~0,-1%"

set "STEPCOVNET_APP_ROOT=%APP_ROOT%"
set "STEPCOVNET_CACHE_DIR=%APP_ROOT_NORM%\\cache"
set "STEPCOVNET_MODELS_BASE_DIR=%APP_ROOT%"
set "STEPCOVNET_PRESETS_DIR=%APP_ROOT_NORM%\\app\\configs\\generation"
set "HF_HOME=%APP_ROOT_NORM%\\cache\\hf_cache"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
set "TORCH_HOME=%APP_ROOT_NORM%\\cache\\torch_cache"
set "STEPCOVNET_MERT_CACHE_DIR=%APP_ROOT_NORM%\\cache\\mert_cache"

set "CLI_EXE=%APP_ROOT_NORM%\\.venv\\Scripts\\stepcovnet-generate.exe"
if not exist "%CLI_EXE%" (
    echo [StepCOVNet] Environment not initialized yet. Run "Launch StepCOVNet.bat --no-gui" first.
    exit /b 1
)

"%CLI_EXE%" %*
exit /b %ERRORLEVEL%
"""


__all__ = [
    "render_windows_cli_wrapper",
    "render_windows_launcher",
]
