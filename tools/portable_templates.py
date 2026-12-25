"""Platform launcher script and README templates for portable ``uv`` desktop bundles."""

from __future__ import annotations

import dataclasses
import re

SUPPORTED_PLATFORMS: tuple[str, ...] = (
    "windows-x64",
    "macos-arm64",
    "linux-x64",
)

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._+-]+$")
_SAFE_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


@dataclasses.dataclass(frozen=True)
class LauncherFile:
    """Single generated launcher or documentation file inside a portable bundle.

    Attributes:
        rel_path: POSIX relative path inside the bundle root directory.
        content: UTF-8 text content of the generated file.
        executable: Whether POSIX execute bits (``0o755``) should be set.
        crlf: Whether line endings should be normalized to Windows CRLF.
    """

    rel_path: str
    content: str
    executable: bool = False
    crlf: bool = False


def validate_template_token(value: str, *, field_name: str) -> str:
    """Validate that a launcher template parameter contains only safe characters.

    Prevents shell, batch, PowerShell, or URL path injection when interpolating
    version/filename/stamp tokens into generated launcher scripts.

    Args:
        value: Raw token string to validate.
        field_name: Parameter name included in error messages.

    Returns:
        Validated trimmed token string.

    Raises:
        ValueError: If ``value`` is empty, contains ``..``, starts with ``.`` or
            ``-``, or includes characters outside ``[A-Za-z0-9._+-]``.
    """
    cleaned = str(value).strip()
    if (
        not cleaned
        or ".." in cleaned
        or cleaned.startswith((".", "-"))
        or not _SAFE_TOKEN_RE.fullmatch(cleaned)
    ):
        raise ValueError(
            f"Unsafe characters in portable template {field_name!r}: {value!r}"
        )
    return cleaned


def _validate_optional_sha256(value: str) -> str:
    """Validate an optional 64-character hex SHA-256 digest.

    Args:
        value: Optional hex SHA-256 digest string (empty string disables check).

    Returns:
        Normalized lowercase 64-char hex digest, or ``""`` when empty.

    Raises:
        ValueError: If ``value`` is non-empty and not a 64-character hex string.
    """
    cleaned = str(value).strip().lower()
    if not cleaned:
        return ""
    if not _SAFE_SHA256_RE.fullmatch(cleaned):
        raise ValueError(f"Expected 64-char hex SHA-256 digest, got {value!r}")
    return cleaned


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
    """
    wheel = validate_template_token(wheel_filename, field_name="wheel_filename")
    py_ver = validate_template_token(python_version, field_name="python_version")
    stamp = validate_template_token(stamp_id, field_name="stamp_id")
    uv_ver = validate_template_token(uv_version, field_name="uv_version")
    preset = validate_template_token(default_preset, field_name="default_preset")
    uv_sha = _validate_optional_sha256(uv_archive_sha256)

    ps_hash_check = (
        f"$h=(Get-FileHash -Path $zip -Algorithm SHA256).Hash.ToLowerInvariant(); "
        f"if($h -ne '{uv_sha}'){{ throw ('uv zip SHA-256 mismatch: ' + $h) }}; "
        if uv_sha
        else ""
    )

    return f"""@echo off
setlocal EnableExtensions

rem Resolve portable bundle root (preserve drive root like E:\\ while stripping trailing \\ elsewhere)
set "APP_ROOT=%~dp0"
if not "%APP_ROOT:~3%"=="" if "%APP_ROOT:~-1%"=="\\" set "APP_ROOT=%APP_ROOT:~0,-1%"
set "APP_ROOT_NORM=%APP_ROOT%"
if "%APP_ROOT_NORM:~-1%"=="\\" set "APP_ROOT_NORM=%APP_ROOT_NORM:~0,-1%"

rem Keep every Python, uv, Hugging Face, Torch, and StepCOVNet file inside this folder
set "STEPCOVNET_APP_ROOT=%APP_ROOT%"
set "STEPCOVNET_CACHE_DIR=%APP_ROOT_NORM%\\cache"
set "STEPCOVNET_MODELS_BASE_DIR=%APP_ROOT%"
set "STEPCOVNET_PRESETS_DIR=%APP_ROOT_NORM%\\app\\configs\\generation"
set "HF_HOME=%APP_ROOT_NORM%\\cache\\hf_cache"
set "TORCH_HOME=%APP_ROOT_NORM%\\cache\\torch_cache"
set "STEPCOVNET_MERT_CACHE_DIR=%APP_ROOT_NORM%\\cache\\mert_cache"
set "UV_PYTHON_INSTALL_DIR=%APP_ROOT_NORM%\\python"
set "UV_CACHE_DIR=%APP_ROOT_NORM%\\cache\\uv_cache"

set "TORCH_BACKEND=%STEPCOVNET_TORCH_BACKEND%"
if "%TORCH_BACKEND%"=="" set "TORCH_BACKEND=auto"
set "FORCE_REINSTALL=0"
set "CONSOLE_MODE=0"
set "EXTRA_ARGS="

:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="--cpu" (
    set "TORCH_BACKEND=cpu"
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
set "UV_BIN=%APP_ROOT_NORM%\\bin\\uv.exe"
if exist "%UV_BIN%" goto uv_ready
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
set "EXPECTED_STAMP={stamp}_%TORCH_BACKEND%"
set "STAMP_FILE=%APP_ROOT_NORM%\\.venv\\.stepcovnet-stamp"
set "VENV_PY=%APP_ROOT_NORM%\\.venv\\Scripts\\python.exe"
set "VENV_PYW=%APP_ROOT_NORM%\\.venv\\Scripts\\pythonw.exe"
set "NEED_SETUP=0"

if "%FORCE_REINSTALL%"=="1" set "NEED_SETUP=1"
if not exist "%VENV_PY%" set "NEED_SETUP=1"
if not exist "%STAMP_FILE%" set "NEED_SETUP=1"
if not "%NEED_SETUP%"=="0" goto after_stamp_check

set "CURRENT_STAMP="
set /p CURRENT_STAMP=<"%STAMP_FILE%"
if not "%CURRENT_STAMP%"=="%EXPECTED_STAMP%" set "NEED_SETUP=1"

:after_stamp_check
if not "%NEED_SETUP%"=="1" goto launch_app

echo.
echo ============================================================================
echo   StepCOVNet Portable Setup (one-time per machine/update)
echo   - Installs isolated Python {py_ver} + PyTorch inside this folder
echo   - Auto-selects NVIDIA CUDA GPU when detected, otherwise CPU
echo   - Default desktop preset: {preset}
echo   - Recommend at least 8 GB free disk space; 100%% offline after setup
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
echo [1/4] Installing isolated Python {py_ver}...
"%UV_BIN%" python install {py_ver}
if errorlevel 1 goto setup_error

echo [2/4] Creating local virtual environment (.venv)...
"%UV_BIN%" venv "%APP_ROOT_NORM%\\.venv" --python {py_ver} --clear
if errorlevel 1 goto setup_error

echo [3/4] Installing PyTorch (%TORCH_BACKEND%) and desktop inference packages...
"%UV_BIN%" pip install --python "%VENV_PY%" --torch-backend "%TORCH_BACKEND%" -r "%APP_ROOT_NORM%\\app\\requirements-desktop.txt"
if errorlevel 1 goto setup_error

echo [4/4] Installing StepCOVNet package...
"%UV_BIN%" pip install --python "%VENV_PY%" --no-deps --force-reinstall "%APP_ROOT_NORM%\\app\\{wheel}"
if errorlevel 1 goto setup_error

> "%STAMP_FILE%" echo %EXPECTED_STAMP%
echo.
echo [StepCOVNet] Setup complete! Launching StepCOVNet...

:launch_app
if not "%CONSOLE_MODE%"=="1" goto launch_gui
"%VENV_PY%" -m stepcovnet.generator.desktop_launch --app-root "%APP_ROOT%" %EXTRA_ARGS%
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
exit /b %RC%

:launch_gui
if exist "%VENV_PYW%" (
    start "" "%VENV_PYW%" -m stepcovnet.generator.desktop_launch --app-root "%APP_ROOT%" %EXTRA_ARGS%
    exit /b 0
)

"%VENV_PY%" -m stepcovnet.generator.desktop_launch --app-root "%APP_ROOT%" %EXTRA_ARGS%
exit /b %ERRORLEVEL%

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


def render_posix_launcher(
    *,
    platform_id: str,
    wheel_filename: str,
    python_version: str,
    stamp_id: str,
    uv_version: str,
    default_preset: str,
    uv_archive_sha256: str = "",
) -> str:
    """Render ``Launch StepCOVNet.command`` (macOS) or ``launch-stepcovnet.sh`` (Linux).

    Compatible with macOS Bash 3.2 under ``set -euo pipefail`` (safe empty array
    expansion ``${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}``), symlinked launchers,
    and exported ``CDPATH``.

    Args:
        platform_id: Target POSIX platform (``"macos-arm64"`` or ``"linux-x64"``).
        wheel_filename: Filename of the bundled StepCOVNet ``.whl`` under ``app/``.
        python_version: Python minor version installed via ``uv`` (e.g. ``"3.13"``).
        stamp_id: Deterministic bundle version + wheel digest stamp string.
        uv_version: Pinned ``uv`` release version used if ``bin/uv`` is fetched.
        default_preset: Default generation preset label shown in setup logs.
        uv_archive_sha256: Optional 64-char hex SHA-256 of the POSIX ``uv`` tarball.

    Returns:
        POSIX bash launcher script text.
    """
    wheel = validate_template_token(wheel_filename, field_name="wheel_filename")
    py_ver = validate_template_token(python_version, field_name="python_version")
    stamp = validate_template_token(stamp_id, field_name="stamp_id")
    uv_ver = validate_template_token(uv_version, field_name="uv_version")
    preset = validate_template_token(default_preset, field_name="default_preset")
    uv_sha = _validate_optional_sha256(uv_archive_sha256)

    uv_asset = (
        "uv-aarch64-apple-darwin.tar.gz"
        if platform_id == "macos-arm64"
        else "uv-x86_64-unknown-linux-gnu.tar.gz"
    )
    gpu_hint = (
        "Apple Silicon Metal (MPS) when available, otherwise CPU"
        if platform_id == "macos-arm64"
        else "NVIDIA CUDA / ROCm GPU when detected, otherwise CPU"
    )
    sha_verify_block = ""
    if uv_sha:
        sha_verify_block = (
            f'        expected_sha="{uv_sha}"\n'
            "        if command -v sha256sum >/dev/null 2>&1; then\n"
            '            actual_sha="$(sha256sum "$tmp_tar" | awk \'{print $1}\')"\n'
            "        else\n"
            '            actual_sha="$(shasum -a 256 "$tmp_tar" | awk \'{print $1}\')"\n'
            "        fi\n"
            '        if [[ "$actual_sha" != "$expected_sha" ]]; then\n'
            '            echo "[StepCOVNet] uv archive SHA-256 mismatch: expected $expected_sha, got $actual_sha" >&2\n'
            "            exit 1\n"
            "        fi\n"
        )

    return f"""#!/usr/bin/env bash
set -euo pipefail

_resolve_script_dir() {{
    local src="${{BASH_SOURCE[0]}}"
    while [[ -L "$src" ]]; do
        local dir
        dir="$(CDPATH= cd -P "$(dirname "$src")" && pwd)"
        src="$(readlink "$src")"
        [[ "$src" != /* ]] && src="$dir/$src"
    done
    CDPATH= cd -P "$(dirname "$src")" && pwd
}}

APP_ROOT="$(_resolve_script_dir)"

# Keep every Python, uv, Hugging Face, Torch, and StepCOVNet file inside this folder
export STEPCOVNET_APP_ROOT="$APP_ROOT"
export STEPCOVNET_CACHE_DIR="$APP_ROOT/cache"
export STEPCOVNET_MODELS_BASE_DIR="$APP_ROOT"
export STEPCOVNET_PRESETS_DIR="$APP_ROOT/app/configs/generation"
export HF_HOME="$APP_ROOT/cache/hf_cache"
export TORCH_HOME="$APP_ROOT/cache/torch_cache"
export STEPCOVNET_MERT_CACHE_DIR="$APP_ROOT/cache/mert_cache"
export UV_PYTHON_INSTALL_DIR="$APP_ROOT/python"
export UV_CACHE_DIR="$APP_ROOT/cache/uv_cache"

TORCH_BACKEND="${{STEPCOVNET_TORCH_BACKEND:-auto}}"
FORCE_REINSTALL=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cpu)
            TORCH_BACKEND="cpu"
            shift
            ;;
        --reinstall)
            FORCE_REINSTALL=1
            shift
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

UV_BIN="$APP_ROOT/bin/uv"
if [[ ! -x "$UV_BIN" ]]; then
    if command -v uv >/dev/null 2>&1; then
        UV_BIN="$(command -v uv)"
    else
        echo "[StepCOVNet] Bundled uv not found. Downloading uv {uv_ver}..."
        mkdir -p "$APP_ROOT/bin"
        tmp_tar="$(mktemp)"
        trap 'rm -f "$tmp_tar"' EXIT
        curl -fsSL "https://github.com/astral-sh/uv/releases/download/{uv_ver}/{uv_asset}" -o "$tmp_tar"
{sha_verify_block}        tar -xzf "$tmp_tar" -C "$APP_ROOT/bin" --strip-components=1
        chmod +x "$APP_ROOT/bin/uv"
        UV_BIN="$APP_ROOT/bin/uv"
    fi
fi

EXPECTED_STAMP="{stamp}_${{TORCH_BACKEND}}"
STAMP_FILE="$APP_ROOT/.venv/.stepcovnet-stamp"
VENV_PY="$APP_ROOT/.venv/bin/python"
NEED_SETUP=0

if [[ "$FORCE_REINSTALL" == "1" || ! -x "$VENV_PY" || ! -f "$STAMP_FILE" ]]; then
    NEED_SETUP=1
else
    CURRENT_STAMP="$(cat "$STAMP_FILE" || true)"
    if [[ "$CURRENT_STAMP" != "$EXPECTED_STAMP" ]]; then
        NEED_SETUP=1
    fi
fi

if [[ "$NEED_SETUP" == "1" ]]; then
    echo ""
    echo "============================================================================"
    echo "  StepCOVNet Portable Setup (one-time per machine/update)"
    echo "  - Installs isolated Python {py_ver} + PyTorch inside this folder"
    echo "  - Auto-selects {gpu_hint}"
    echo "  - Default desktop preset: {preset}"
    echo "  - Recommend at least 8 GB free disk space; 100% offline after setup"
    echo "============================================================================"
    echo ""

    echo "[1/4] Installing isolated Python {py_ver}..."
    "$UV_BIN" python install {py_ver}

    echo "[2/4] Creating local virtual environment (.venv)..."
    "$UV_BIN" venv "$APP_ROOT/.venv" --python {py_ver} --clear

    echo "[3/4] Installing PyTorch (${{TORCH_BACKEND}}) and desktop inference packages..."
    "$UV_BIN" pip install --python "$VENV_PY" --torch-backend "$TORCH_BACKEND" -r "$APP_ROOT/app/requirements-desktop.txt"

    echo "[4/4] Installing StepCOVNet package..."
    "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$APP_ROOT/app/{wheel}"

    printf '%s\\n' "$EXPECTED_STAMP" > "$STAMP_FILE"
    echo ""
    echo "[StepCOVNet] Setup complete! Launching StepCOVNet..."
fi

exec "$VENV_PY" -m stepcovnet.generator.desktop_launch --app-root "$APP_ROOT" ${{EXTRA_ARGS[@]+"${{EXTRA_ARGS[@]}}"}}
"""


def render_posix_cli_wrapper() -> str:
    """Render ``stepcovnet-cli.sh`` for macOS/Linux portable bundles.

    Returns:
        POSIX bash CLI wrapper script text.
    """
    return """#!/usr/bin/env bash
set -euo pipefail

_resolve_script_dir() {
    local src="${BASH_SOURCE[0]}"
    while [[ -L "$src" ]]; do
        local dir
        dir="$(CDPATH= cd -P "$(dirname "$src")" && pwd)"
        src="$(readlink "$src")"
        [[ "$src" != /* ]] && src="$dir/$src"
    done
    CDPATH= cd -P "$(dirname "$src")" && pwd
}

APP_ROOT="$(_resolve_script_dir)"

export STEPCOVNET_APP_ROOT="$APP_ROOT"
export STEPCOVNET_CACHE_DIR="$APP_ROOT/cache"
export STEPCOVNET_MODELS_BASE_DIR="$APP_ROOT"
export STEPCOVNET_PRESETS_DIR="$APP_ROOT/app/configs/generation"
export HF_HOME="$APP_ROOT/cache/hf_cache"
export TORCH_HOME="$APP_ROOT/cache/torch_cache"
export STEPCOVNET_MERT_CACHE_DIR="$APP_ROOT/cache/mert_cache"

CLI_BIN="$APP_ROOT/.venv/bin/stepcovnet-generate"
if [[ ! -x "$CLI_BIN" ]]; then
    echo "[StepCOVNet] Environment not initialized yet. Run the launcher with --no-gui first." >&2
    exit 1
fi

exec "$CLI_BIN" "$@"
"""


def render_portable_readme(
    *,
    version: str,
    platform_id: str,
    python_version: str,
    default_preset: str,
) -> str:
    """Render concise end-user ``README-PORTABLE.txt`` for the portable folder.

    Args:
        version: StepCOVNet version string.
        platform_id: Target platform identifier.
        python_version: Python minor version bootstrapped by ``uv``.
        default_preset: Default generation preset name.

    Returns:
        Plain-text README content.
    """
    if platform_id == "windows-x64":
        launcher_cmd = "Launch StepCOVNet.bat"
        cli_cmd = "StepCOVNet CLI.bat"
        gpu_line = (
            "Automatically installs NVIDIA CUDA PyTorch when an NVIDIA GPU is "
            "detected, or CPU PyTorch otherwise."
        )
        platform_note = ""
    elif platform_id == "macos-arm64":
        launcher_cmd = "Launch StepCOVNet.command"
        cli_cmd = "./stepcovnet-cli.sh"
        gpu_line = (
            "Automatically uses Apple Silicon Metal (MPS) acceleration when "
            "available, or CPU otherwise."
        )
        platform_note = (
            "\nmacOS Gatekeeper Note\n"
            "---------------------\n"
            "If macOS blocks an unsigned downloaded archive, remove the quarantine\n"
            "attribute once from Terminal inside this folder:\n"
            "    xattr -dr com.apple.quarantine .\n"
        )
    else:
        launcher_cmd = "./launch-stepcovnet.sh"
        cli_cmd = "./stepcovnet-cli.sh"
        gpu_line = (
            "Automatically installs NVIDIA CUDA / ROCm PyTorch when detected, "
            "or CPU PyTorch otherwise."
        )
        platform_note = ""

    return f"""StepCOVNet Portable {version} ({platform_id})
====================================================================

Quick Start
-----------
1. Extract this entire folder somewhere writable (e.g., Documents\\StepCOVNet).
2. Run `{launcher_cmd}`.
   - First launch downloads an isolated Python {python_version} + PyTorch runtime
     inside this folder (~3.5 GB CPU / ~6 GB NVIDIA CUDA; recommend >= 8 GB free).
   - {gpu_line}
   - Every launch afterwards starts in ~1-2 seconds and runs 100% offline.

Useful Options
--------------
- Check detected GPU & preset status:  `{launcher_cmd} --check`
- Force CPU PyTorch (e.g. old driver): `{launcher_cmd} --cpu`
- Re-run environment setup:            `{launcher_cmd} --reinstall`
- Sync `{default_preset}` preset weights from a mirror:
    `{launcher_cmd} --download-preset --weights-base-url <https://...>`
- Run the CLI directly:
    `{cli_cmd} --audio_path song.mp3 --output_dir out --all_difficulties`
{platform_note}
Where Generated Charts Go
-------------------------
Copy the exported song folder into your `Songs/` directory in StepMania 5,
ITGmania, or Project OutFox.

Uninstall / Move
----------------
Everything (Python, packages, models, and caches) stays inside this folder.
Move the folder anywhere or delete it to uninstall cleanly.
"""


def build_platform_launchers(
    *,
    platform_id: str,
    version: str,
    wheel_filename: str,
    python_version: str,
    stamp_id: str,
    uv_version: str,
    default_preset: str,
    uv_archive_sha256: str = "",
) -> list[LauncherFile]:
    """Generate all platform launcher scripts and README for ``platform_id``.

    Args:
        platform_id: Target platform (``"windows-x64"``, ``"macos-arm64"``, or
            ``"linux-x64"``).
        version: StepCOVNet version string.
        wheel_filename: Bundled ``.whl`` filename under ``app/``.
        python_version: Python minor version installed by ``uv``.
        stamp_id: Deterministic bundle stamp prefix.
        uv_version: Pinned ``uv`` version for fallback download.
        default_preset: Default generation preset name.
        uv_archive_sha256: Optional 64-char hex SHA-256 for fallback ``uv`` download.

    Returns:
        Ordered list of :class:`LauncherFile` descriptors to write into the bundle.

    Raises:
        ValueError: If ``platform_id`` is unsupported or any token is unsafe.
    """
    if platform_id not in SUPPORTED_PLATFORMS:
        raise ValueError(
            f"Unsupported platform {platform_id!r}; expected one of {SUPPORTED_PLATFORMS}."
        )
    safe_ver = validate_template_token(version, field_name="version")
    readme = LauncherFile(
        rel_path="README-PORTABLE.txt",
        content=render_portable_readme(
            version=safe_ver,
            platform_id=platform_id,
            python_version=validate_template_token(
                python_version, field_name="python_version"
            ),
            default_preset=validate_template_token(
                default_preset, field_name="default_preset"
            ),
        ),
        executable=False,
        crlf=platform_id == "windows-x64",
    )
    if platform_id == "windows-x64":
        return [
            LauncherFile(
                rel_path="Launch StepCOVNet.bat",
                content=render_windows_launcher(
                    wheel_filename=wheel_filename,
                    python_version=python_version,
                    stamp_id=stamp_id,
                    uv_version=uv_version,
                    default_preset=default_preset,
                    uv_archive_sha256=uv_archive_sha256,
                ),
                executable=False,
                crlf=True,
            ),
            LauncherFile(
                rel_path="StepCOVNet CLI.bat",
                content=render_windows_cli_wrapper(),
                executable=False,
                crlf=True,
            ),
            readme,
        ]

    launcher_name = (
        "Launch StepCOVNet.command"
        if platform_id == "macos-arm64"
        else "launch-stepcovnet.sh"
    )
    return [
        LauncherFile(
            rel_path=launcher_name,
            content=render_posix_launcher(
                platform_id=platform_id,
                wheel_filename=wheel_filename,
                python_version=python_version,
                stamp_id=stamp_id,
                uv_version=uv_version,
                default_preset=default_preset,
                uv_archive_sha256=uv_archive_sha256,
            ),
            executable=True,
            crlf=False,
        ),
        LauncherFile(
            rel_path="stepcovnet-cli.sh",
            content=render_posix_cli_wrapper(),
            executable=True,
            crlf=False,
        ),
        readme,
    ]


__all__ = [
    "LauncherFile",
    "SUPPORTED_PLATFORMS",
    "build_platform_launchers",
    "render_portable_readme",
    "render_posix_cli_wrapper",
    "render_posix_launcher",
    "render_windows_cli_wrapper",
    "render_windows_launcher",
    "validate_template_token",
]
