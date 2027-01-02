"""POSIX (macOS/Linux) launcher, CLI wrapper, and portable README templates."""

from __future__ import annotations

from tools.release import portable_templates_common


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
    preset = portable_templates_common.validate_template_token(
        default_preset, field_name="default_preset"
    )
    uv_sha = portable_templates_common.validate_optional_sha256(uv_archive_sha256)

    uv_asset = (
        "uv-aarch64-apple-darwin.tar.gz"
        if platform_id == "macos-arm64"
        else "uv-x86_64-unknown-linux-gnu.tar.gz"
    )
    offline_default_backend = "auto" if platform_id == "macos-arm64" else "cpu"
    default_torch_backend = "online"
    gpu_hint = (
        "Lightweight Online shell by default; opt in to Offline Apple Silicon (MPS) anytime inside Models"
        if platform_id == "macos-arm64"
        else "Lightweight Online shell by default; opt in to Offline CPU / NVIDIA CUDA anytime inside Models"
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
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export TORCH_HOME="$APP_ROOT/cache/torch_cache"
export STEPCOVNET_MERT_CACHE_DIR="$APP_ROOT/cache/mert_cache"
export UV_PYTHON_INSTALL_DIR="$APP_ROOT/python"
export UV_CACHE_DIR="$APP_ROOT/cache/uv_cache"

TORCH_BACKEND="${{STEPCOVNET_TORCH_BACKEND:-}}"
EXPLICIT_BACKEND=0
OFFLINE_REQUESTED=0
if [[ -n "$TORCH_BACKEND" ]]; then
    EXPLICIT_BACKEND=1
else
    TORCH_BACKEND="{default_torch_backend}"
fi
FORCE_REINSTALL=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --online)
            TORCH_BACKEND="online"
            EXPLICIT_BACKEND=1
            OFFLINE_REQUESTED=0
            shift
            ;;
        --offline)
            TORCH_BACKEND="{offline_default_backend}"
            EXPLICIT_BACKEND=1
            OFFLINE_REQUESTED=1
            shift
            ;;
        --cpu)
            TORCH_BACKEND="cpu"
            EXPLICIT_BACKEND=1
            OFFLINE_REQUESTED=0
            shift
            ;;
        --gpu)
            TORCH_BACKEND="auto"
            EXPLICIT_BACKEND=1
            OFFLINE_REQUESTED=0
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

STAMP_FILE="$APP_ROOT/.venv/.stepcovnet-stamp"
VENV_PY="$APP_ROOT/.venv/bin/python"
CURRENT_STAMP=""
if [[ -f "$STAMP_FILE" ]]; then
    CURRENT_STAMP="$(cat "$STAMP_FILE" || true)"
fi
OLD_PY=""
OLD_REQ=""
OLD_BACKEND=""
STAMP_RE='^.+_py([0-9.]+)_[A-Za-z0-9]+_([A-Za-z0-9]+)_([A-Za-z0-9._+-]+)$'
if [[ "$CURRENT_STAMP" =~ $STAMP_RE ]]; then
    OLD_PY="${{BASH_REMATCH[1]}}"
    OLD_REQ="${{BASH_REMATCH[2]}}"
    OLD_BACKEND="${{BASH_REMATCH[3]}}"
elif [[ "$CURRENT_STAMP" == "{stamp}_"* ]]; then
    SAVED_BACKEND="${{CURRENT_STAMP#{stamp}_}}"
    if [[ "$SAVED_BACKEND" =~ ^[A-Za-z0-9._+-]+$ ]]; then
        OLD_BACKEND="$SAVED_BACKEND"
    fi
fi
if [[ "$OFFLINE_REQUESTED" == "1" && "$FORCE_REINSTALL" == "0" && -n "$OLD_BACKEND" && "$OLD_BACKEND" != "online" ]]; then
    TORCH_BACKEND="$OLD_BACKEND"
elif [[ "$EXPLICIT_BACKEND" == "0" && "$FORCE_REINSTALL" == "0" && -n "$OLD_BACKEND" ]]; then
    TORCH_BACKEND="$OLD_BACKEND"
fi
EXPECTED_STAMP="{stamp}_${{TORCH_BACKEND}}"
EXPECTED_REQ="{expected_req}"
NEED_SETUP=0

if [[ "$FORCE_REINSTALL" == "1" || ! -x "$VENV_PY" || ! -f "$STAMP_FILE" ]]; then
    NEED_SETUP=1
elif [[ "$CURRENT_STAMP" != "$EXPECTED_STAMP" ]]; then
    NEED_SETUP=1
fi

if [[ "$NEED_SETUP" == "1" ]]; then
    _install_reqs() {{
        if [[ "$TORCH_BACKEND" == "online" && -f "$APP_ROOT/app/requirements-desktop-online.txt" ]]; then
            "$UV_BIN" pip install --python "$VENV_PY" -r "$APP_ROOT/app/requirements-desktop-online.txt"
        else
            "$UV_BIN" pip install --python "$VENV_PY" --torch-backend "$TORCH_BACKEND" -r "$APP_ROOT/app/requirements-desktop.txt"
        fi
    }}
    UPDATED_IN_PLACE=0
    if [[ "$FORCE_REINSTALL" == "0" && -x "$VENV_PY" && "$OLD_PY" == "{py_ver}" && "$OLD_BACKEND" == "online" && "$TORCH_BACKEND" != "online" ]]; then
        echo "[StepCOVNet] Installing Offline AI engine ($TORCH_BACKEND) into existing Python {py_ver} runtime..."
        if _install_reqs && \
           "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$APP_ROOT/app/{wheel}"; then
            UPDATED_IN_PLACE=1
        else
            echo "[StepCOVNet] Incremental offline upgrade failed; rebuilding local environment..."
        fi
    elif [[ "$FORCE_REINSTALL" == "0" && -x "$VENV_PY" && "$OLD_PY" == "{py_ver}" && "$OLD_BACKEND" == "$TORCH_BACKEND" ]]; then
        if [[ -n "$EXPECTED_REQ" && "$OLD_REQ" == "$EXPECTED_REQ" ]]; then
            echo "[StepCOVNet] Applying app update (keeping existing Python {py_ver} and $TORCH_BACKEND runtime)..."
            if "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$APP_ROOT/app/{wheel}"; then
                UPDATED_IN_PLACE=1
            else
                echo "[StepCOVNet] Fast update failed; rebuilding local environment..."
            fi
        else
            echo "[StepCOVNet] Updating packages (keeping existing Python {py_ver} and $TORCH_BACKEND runtime)..."
            if _install_reqs && \
               "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$APP_ROOT/app/{wheel}"; then
                UPDATED_IN_PLACE=1
            else
                echo "[StepCOVNet] Incremental update failed; rebuilding local environment..."
            fi
        fi
    fi

    if [[ "$UPDATED_IN_PLACE" == "0" ]]; then
        echo ""
        echo "============================================================================"
        echo "  StepCOVNet Portable Setup (one-time per machine)"
        echo "  - Installs isolated Python {py_ver} inside this folder"
        echo "  - {gpu_hint}"
        echo "  - Default desktop preset: {preset}"
        echo "  - Future app updates apply in seconds without re-downloading dependencies"
        echo "============================================================================"
        echo ""

        echo "[1/4] Installing isolated Python {py_ver}..."
        "$UV_BIN" python install {py_ver}

        echo "[2/4] Creating local virtual environment (.venv)..."
        "$UV_BIN" venv "$APP_ROOT/.venv" --python {py_ver} --clear

        echo "[3/4] Installing desktop packages (${{TORCH_BACKEND}})..."
        _install_reqs

        echo "[4/4] Installing StepCOVNet package..."
        "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$APP_ROOT/app/{wheel}"
    fi

    printf '%s\\n' "$EXPECTED_STAMP" > "$STAMP_FILE"
    rm -rf "$APP_ROOT/cache/uv_cache"
    echo ""
    echo "[StepCOVNet] Ready! Launching StepCOVNet..."
fi

exec "$VENV_PY" -m stepcovnet.desktop.launch --app-root "$APP_ROOT" ${{EXTRA_ARGS[@]+"${{EXTRA_ARGS[@]}}"}}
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
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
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

    Raises:
        ValueError: If ``platform_id`` is unsupported or any token is unsafe.
    """
    if platform_id not in portable_templates_common.SUPPORTED_PLATFORMS:
        raise ValueError(
            f"Unsupported platform {platform_id!r}; expected one of "
            f"{portable_templates_common.SUPPORTED_PLATFORMS}."
        )
    safe_ver = portable_templates_common.validate_template_token(
        version, field_name="version"
    )
    safe_py_ver = portable_templates_common.validate_template_token(
        python_version, field_name="python_version"
    )
    safe_preset = portable_templates_common.validate_template_token(
        default_preset, field_name="default_preset"
    )
    if platform_id == "windows-x64":
        launcher_cmd = "Launch StepCOVNet.bat"
        cli_cmd = "StepCOVNet CLI.bat"
        gpu_line = (
            "Installs lightweight CPU PyTorch (~180 MB) by default; opt in to "
            "NVIDIA CUDA GPU acceleration during setup, in Models, or via --gpu."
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
            "Installs lightweight CPU PyTorch (~180 MB) by default; pass --gpu "
            "or opt in under Models for NVIDIA CUDA / ROCm GPU acceleration."
        )
        platform_note = ""

    return f"""StepCOVNet Portable {safe_ver} ({platform_id})
====================================================================

Quick Start
-----------
1. Extract this folder somewhere writable.
2. Run `{launcher_cmd}`.
   - First launch installs isolated Python {safe_py_ver} + CPU PyTorch inside this folder.
   - {gpu_line}
   - Subsequent launches start offline.

Options
-------
- Status:         `{launcher_cmd} --check`
- Enable GPU:     `{launcher_cmd} --gpu`
- Force CPU:      `{launcher_cmd} --cpu`
- Reinstall:      `{launcher_cmd} --reinstall`
- Sync `{safe_preset}`:   `{launcher_cmd} --download-preset --weights-base-url <https://...>`
- CLI:            `{cli_cmd} --audio_path song.mp3 --output_dir out --all_difficulties`
{platform_note}
Exports
-------
Copy exported song folders into your StepMania `Songs/` directory.

Uninstall
---------
Move or delete this folder.
"""


__all__ = [
    "render_portable_readme",
    "render_posix_cli_wrapper",
    "render_posix_launcher",
]
