"""Build native macOS (.dmg with .app bundle) and Linux (.AppImage) installers."""

from __future__ import annotations

import argparse
import collections.abc
import dataclasses
import hashlib
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

from tools.release import (
    appimage_zsync,
    license_compliance,
    linux_appimage_runtime,
    portable_templates,
)

_HASH_CHUNK_BYTES: int = 1024 * 1024
_BUILD_TIMEOUT_SEC: float = 600.0
_ELF_MAGIC: bytes = b"\x7fELF"
_PNG_MAGIC: bytes = b"\x89PNG\r\n\x1a\n"
_ICNS_TYPE_512: bytes = b"ic09"
_ICNS_EXPECTED_DIM: int = 512


@dataclasses.dataclass(frozen=True)
class UnixInstallerResult:
    """Output artifacts produced by macOS ``.dmg`` or Linux ``.AppImage`` builders.

    Attributes:
        platform_id: Target platform (``"macos-arm64"`` or ``"linux-x64"``).
        artifact_path: Path to the compiled ``.dmg`` or ``.AppImage`` file.
        sha256_path: Path to the companion ``.sha256`` checksum file.
        artifact_sha256: Lowercase 64-character hex SHA-256 digest.
        artifact_size_bytes: Artifact file size in bytes.
        zsync_path: Optional companion ``.zsync`` delta-update file for Linux AppImages.
    """

    platform_id: str
    artifact_path: pathlib.Path
    sha256_path: pathlib.Path
    artifact_sha256: str
    artifact_size_bytes: int
    zsync_path: pathlib.Path | None = None


def _compute_sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def build_icns_from_png(png_path: pathlib.Path, out_icns: pathlib.Path) -> pathlib.Path:
    """Wrap a 512x512 PNG icon in a valid Apple ``.icns`` (``ic09``) container.

    Uses zero external dependencies and validates the PNG IHDR dimensions
    (512x512) before writing the ``ic09`` chunk supported on macOS 10.7+.

    Args:
        png_path: Path to the source 512x512 PNG image (e.g. ``resources/icon.png``).
        out_icns: Destination ``.icns`` file path.

    Returns:
        Resolved path to ``out_icns``.

    Raises:
        FileNotFoundError: If ``png_path`` does not exist.
        ValueError: If ``png_path`` is not a valid 512x512 PNG file.
    """
    src = png_path.resolve()
    if not src.is_file():
        raise FileNotFoundError(f"PNG icon not found: {src}")
    png_bytes = src.read_bytes()
    if (
        len(png_bytes) < 24
        or not png_bytes.startswith(_PNG_MAGIC)
        or png_bytes[12:16] != b"IHDR"
    ):
        raise ValueError(f"Expected valid PNG icon file at {src}")
    width, height = struct.unpack(">II", png_bytes[16:24])
    if (width, height) != (_ICNS_EXPECTED_DIM, _ICNS_EXPECTED_DIM):
        raise ValueError(
            f"Expected 512x512 PNG for ic09 .icns icon, got {width}x{height} at {src}"
        )
    chunk_len = 8 + len(png_bytes)
    total_len = 8 + chunk_len
    payload = (
        b"icns"
        + struct.pack(">I", total_len)
        + _ICNS_TYPE_512
        + struct.pack(">I", chunk_len)
        + png_bytes
    )
    out_icns.parent.mkdir(parents=True, exist_ok=True)
    out_icns.write_bytes(payload)
    return out_icns.resolve()


def render_macos_info_plist(
    *,
    version: str,
    has_icon: bool,
    channel: str = "stable",
) -> str:
    """Render ``Contents/Info.plist`` for ``StepCOVNet.app``.

    Args:
        version: Package version string (e.g. ``"2.1.0"``).
        has_icon: Whether ``Contents/Resources/AppIcon.icns`` is bundled.
        channel: Release channel (``"stable"`` or ``"nightly"``).

    Returns:
        XML ``Info.plist`` document string.
    """
    safe_ver = portable_templates.validate_template_token(version, field_name="version")
    is_nightly = portable_templates.normalize_release_channel(channel) == "nightly"
    app_name = portable_templates.resolve_app_display_name(channel)
    bundle_id = "net.stepcov.desktop.nightly" if is_nightly else "net.stepcov.desktop"
    icon_block = (
        "    <key>CFBundleIconFile</key>\n    <string>AppIcon</string>\n"
        if has_icon
        else ""
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>{app_name}</string>
    <key>CFBundleExecutable</key>
    <string>StepCOVNet</string>
    <key>CFBundleIdentifier</key>
    <string>{bundle_id}</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>{app_name}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>{safe_ver}</string>
    <key>CFBundleVersion</key>
    <string>{safe_ver}</string>
{icon_block}    <key>LSMinimumSystemVersion</key>
    <string>13.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
"""


def render_macos_app_launcher(
    *,
    wheel_filename: str,
    python_version: str,
    stamp_id: str,
    channel: str = "stable",
) -> str:
    """Render ``StepCOVNet.app/Contents/MacOS/StepCOVNet`` executable launcher.

    Compatible with macOS Bash 3.2 (safe empty-array expansion under ``set -u``
    and ``printf '%q'`` quoting when relaunching first-run setup in Terminal).
    Stores the isolated ``.venv``, ``cache/``, and ``models/`` under
    ``~/Library/Application Support/StepCOVNet`` so the ``.app`` bundle can run
    from read-only ``/Applications`` or a mounted ``.dmg``.

    Args:
        wheel_filename: Bundled ``stepcovnet-*.whl`` filename.
        python_version: Python minor version installed via ``uv``.
        stamp_id: Deterministic bundle version + wheel digest stamp string.

    Returns:
        POSIX bash launcher script text.
    """
    wheel = portable_templates.validate_template_token(
        wheel_filename, field_name="wheel_filename"
    )
    py_ver = portable_templates.validate_template_token(
        python_version, field_name="python_version"
    )
    stamp = portable_templates.validate_template_token(stamp_id, field_name="stamp_id")
    expected_req = portable_templates.extract_stamp_req_hash(stamp)
    app_name = portable_templates.resolve_app_display_name(channel)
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

MACOS_DIR="$(_resolve_script_dir)"
BUNDLE_DIR="$(CDPATH= cd -P "$MACOS_DIR/../Resources/bundle" && pwd)"
DATA_DIR="${{STEPCOVNET_APP_ROOT:-$HOME/Library/Application Support/{app_name}}}"

mkdir -p "$DATA_DIR/cache" "$DATA_DIR/models"

export STEPCOVNET_BUNDLE_ROOT="$BUNDLE_DIR"
export STEPCOVNET_APP_ROOT="$DATA_DIR"
export STEPCOVNET_CACHE_DIR="$DATA_DIR/cache"
export STEPCOVNET_MODELS_BASE_DIR="$DATA_DIR"
export STEPCOVNET_PRESETS_DIR="$DATA_DIR/app/configs/generation"
export HF_HOME="$DATA_DIR/cache/hf_cache"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export TORCH_HOME="$DATA_DIR/cache/torch_cache"
export STEPCOVNET_MERT_CACHE_DIR="$DATA_DIR/cache/mert_cache"
export UV_CACHE_DIR="$DATA_DIR/cache/uv_cache"
export UV_PYTHON_INSTALL_DIR="$DATA_DIR/cache/uv_python"

TORCH_BACKEND="${{STEPCOVNET_TORCH_BACKEND:-}}"
EXPLICIT_BACKEND=0
if [[ -n "$TORCH_BACKEND" ]]; then
    EXPLICIT_BACKEND=1
else
    TORCH_BACKEND="online"
fi
OFFLINE_REQUESTED=0
REINSTALL=0
EXTRA_ARGS=()

for arg in "$@"; do
    case "$arg" in
        --reinstall) REINSTALL=1 ;;
        --online) TORCH_BACKEND="online"; EXPLICIT_BACKEND=1; OFFLINE_REQUESTED=0 ;;
        --offline) TORCH_BACKEND="auto"; EXPLICIT_BACKEND=1; OFFLINE_REQUESTED=1 ;;
        --cpu) TORCH_BACKEND="cpu"; EXPLICIT_BACKEND=1; OFFLINE_REQUESTED=0 ;;
        --gpu) TORCH_BACKEND="auto"; EXPLICIT_BACKEND=1; OFFLINE_REQUESTED=0 ;;
        *) EXTRA_ARGS+=("$arg") ;;
    esac
done

STAMP_FILE="$DATA_DIR/.venv/.stepcovnet-stamp"
VENV_PY="$DATA_DIR/.venv/bin/python"
UV_BIN="$BUNDLE_DIR/bin/uv"

sync_bundle_metadata() {{
    rm -rf "$DATA_DIR/app"
    cp -R "$BUNDLE_DIR/app" "$DATA_DIR/app"
    if [[ -d "$BUNDLE_DIR/resources" ]]; then
        rm -rf "$DATA_DIR/resources"
        cp -R "$BUNDLE_DIR/resources" "$DATA_DIR/resources"
    fi
}}

CURRENT_STAMP=""
if [[ -f "$STAMP_FILE" ]]; then
    CURRENT_STAMP="$(cat "$STAMP_FILE" 2>/dev/null || true)"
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
if [[ "$OFFLINE_REQUESTED" -eq 1 && "$REINSTALL" -eq 0 && -n "$OLD_BACKEND" && "$OLD_BACKEND" != "online" ]]; then
    TORCH_BACKEND="$OLD_BACKEND"
elif [[ "$EXPLICIT_BACKEND" -eq 0 && "$REINSTALL" -eq 0 && -n "$OLD_BACKEND" ]]; then
    TORCH_BACKEND="$OLD_BACKEND"
fi
EXPECTED_STAMP="{stamp}_${{TORCH_BACKEND}}"
EXPECTED_REQ="{expected_req}"

if [[ "$REINSTALL" -eq 0 && -x "$VENV_PY" && "$CURRENT_STAMP" == "$EXPECTED_STAMP" ]]; then
    if [[ ! -d "$DATA_DIR/app" ]]; then
        sync_bundle_metadata
    fi
    exec "$VENV_PY" -m stepcovnet.desktop.launch --app-root "$DATA_DIR" ${{EXTRA_ARGS[@]+"${{EXTRA_ARGS[@]}}"}}
fi

sync_bundle_metadata

if [[ "${{STEPCOVNET_IN_TERMINAL:-0}}" != "1" && "$REINSTALL" -eq 0 && -x "$VENV_PY" && "$OLD_PY" == "{py_ver}" && "$OLD_BACKEND" == "$TORCH_BACKEND" && -n "$EXPECTED_REQ" && "$OLD_REQ" == "$EXPECTED_REQ" ]]; then
    if "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$DATA_DIR/app/{wheel}" >/dev/null 2>&1; then
        printf '%s\\n' "$EXPECTED_STAMP" > "$STAMP_FILE"
        rm -rf "$DATA_DIR/cache/uv_cache"
        exec "$VENV_PY" -m stepcovnet.desktop.launch --app-root "$DATA_DIR" ${{EXTRA_ARGS[@]+"${{EXTRA_ARGS[@]}}"}}
    fi
fi

if [[ ! -t 1 && "${{STEPCOVNET_IN_TERMINAL:-0}}" != "1" ]]; then
    SETUP_CMD="$DATA_DIR/cache/first_run_setup.command"
    {{
        printf '#!/usr/bin/env bash\\n'
        printf 'set -euo pipefail\\n'
        printf 'export STEPCOVNET_IN_TERMINAL=1\\n'
        printf 'export STEPCOVNET_APP_ROOT=%q\\n' "$DATA_DIR"
        printf 'export STEPCOVNET_TORCH_BACKEND=%q\\n' "$TORCH_BACKEND"
        printf 'exec %q' "$MACOS_DIR/StepCOVNet"
        for fwd in "$@"; do
            printf ' %q' "$fwd"
        done
        printf '\\n'
    }} > "$SETUP_CMD"
    chmod +x "$SETUP_CMD"
    open -a Terminal "$SETUP_CMD"
    exit 0
fi

_install_reqs() {{
    if [[ "$TORCH_BACKEND" == "online" && -f "$DATA_DIR/app/requirements-desktop-online.txt" ]]; then
        "$UV_BIN" pip install --python "$VENV_PY" -r "$DATA_DIR/app/requirements-desktop-online.txt"
    else
        "$UV_BIN" pip install --python "$VENV_PY" --torch-backend "$TORCH_BACKEND" -r "$DATA_DIR/app/requirements-desktop.txt"
    fi
}}

UPDATED_IN_PLACE=0
if [[ "$REINSTALL" -eq 0 && -x "$VENV_PY" && "$OLD_PY" == "{py_ver}" && "$OLD_BACKEND" == "online" && "$TORCH_BACKEND" != "online" ]]; then
    echo "Installing Offline Engine"
    if _install_reqs && \
       "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$DATA_DIR/app/{wheel}"; then
        UPDATED_IN_PLACE=1
    fi
elif [[ "$REINSTALL" -eq 0 && -x "$VENV_PY" && "$OLD_PY" == "{py_ver}" && "$OLD_BACKEND" == "$TORCH_BACKEND" ]]; then
    echo "Updating {app_name}"
    if _install_reqs && \
       "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$DATA_DIR/app/{wheel}"; then
        UPDATED_IN_PLACE=1
    fi
fi

if [[ "$UPDATED_IN_PLACE" -eq 0 ]]; then
    echo "{app_name} Setup"
    echo "[1/4] Python {py_ver}"
    "$UV_BIN" python install {py_ver}
    echo "[2/4] Environment"
    "$UV_BIN" venv "$DATA_DIR/.venv" --python {py_ver} --clear
    echo "[3/4] Packages ($TORCH_BACKEND)"
    _install_reqs
    echo "[4/4] Launch"
    "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$DATA_DIR/app/{wheel}"
fi
printf '%s\\n' "$EXPECTED_STAMP" > "$STAMP_FILE"
rm -rf "$DATA_DIR/cache/uv_cache"

exec "$VENV_PY" -m stepcovnet.desktop.launch --app-root "$DATA_DIR" ${{EXTRA_ARGS[@]+"${{EXTRA_ARGS[@]}}"}}
"""


def render_linux_desktop_entry(*, version: str, channel: str = "stable") -> str:
    """Render ``stepcovnet.desktop`` Freedesktop entry for Linux AppImage.

    Args:
        version: Package version string.
        channel: Release channel (``"stable"`` or ``"nightly"``).

    Returns:
        Freedesktop ``.desktop`` file contents.
    """
    safe_ver = portable_templates.validate_template_token(version, field_name="version")
    app_name = portable_templates.resolve_app_display_name(channel)
    return f"""[Desktop Entry]
Type=Application
Name={app_name}
GenericName=StepMania Chart Generator
Comment=Generate playable StepMania charts from audio with AI
Exec=AppRun
Icon=stepcovnet
Categories=AudioVideo;Audio;Music;
Terminal=false
X-AppImage-Version={safe_ver}
"""


def render_linux_apprun(
    *,
    wheel_filename: str,
    python_version: str,
    stamp_id: str,
    channel: str = "stable",
) -> str:
    """Render ``AppRun`` executable entrypoint for Linux AppImage bundles.

    Launches the bundled offline Python + PySide6 + CPU PyTorch runtime under
    ``$APPDIR/usr/python`` immediately when present (zero network or first-run
    delay), while storing writable caches, models, and optional ``--gpu`` CUDA
    overlay virtual environments under
    ``${XDG_DATA_HOME:-$HOME/.local/share}/StepCOVNet`` (or ``StepCOVNet Nightly``
    for ``channel="nightly"``).

    Args:
        wheel_filename: Bundled ``stepcovnet-*.whl`` filename.
        python_version: Python minor version installed via ``uv``.
        stamp_id: Deterministic bundle version + wheel digest stamp string.
        channel: Release channel (``"stable"`` or ``"nightly"``).

    Returns:
        POSIX bash ``AppRun`` launcher script text.
    """
    wheel = portable_templates.validate_template_token(
        wheel_filename, field_name="wheel_filename"
    )
    py_ver = portable_templates.validate_template_token(
        python_version, field_name="python_version"
    )
    stamp = portable_templates.validate_template_token(stamp_id, field_name="stamp_id")
    expected_req = portable_templates.extract_stamp_req_hash(stamp)
    app_name = portable_templates.resolve_app_display_name(channel)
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

BUNDLE_DIR="${{APPDIR:-$(_resolve_script_dir)}}"
DATA_DIR="${{STEPCOVNET_APP_ROOT:-${{XDG_DATA_HOME:-$HOME/.local/share}}/{app_name}}}"

mkdir -p "$DATA_DIR/cache" "$DATA_DIR/models"

export STEPCOVNET_APP_ROOT="$DATA_DIR"
export STEPCOVNET_BUNDLE_ROOT="$BUNDLE_DIR"
export STEPCOVNET_CACHE_DIR="$DATA_DIR/cache"
export STEPCOVNET_MODELS_BASE_DIR="$DATA_DIR"
export STEPCOVNET_PRESETS_DIR="$DATA_DIR/app/configs/generation"
export HF_HOME="$DATA_DIR/cache/hf_cache"
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export TORCH_HOME="$DATA_DIR/cache/torch_cache"
export STEPCOVNET_MERT_CACHE_DIR="$DATA_DIR/cache/mert_cache"
export UV_CACHE_DIR="$DATA_DIR/cache/uv_cache"
export UV_PYTHON_INSTALL_DIR="$DATA_DIR/cache/uv_python"
export PYWEBVIEW_GUI="${{PYWEBVIEW_GUI:-qt}}"
export QT_API="${{QT_API:-pyside6}}"
export PYTHONNOUSERSITE=1
unset PYTHONHOME PYTHONPATH

export STEPCOVNET_ORIG_LD_LIBRARY_PATH="${{LD_LIBRARY_PATH:-}}"
if [[ -d "$BUNDLE_DIR/usr/lib" ]]; then
    export LD_LIBRARY_PATH="${{LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}}$BUNDLE_DIR/usr/lib"
fi

# AppImage mounts and Firejail sandboxes restrict Chromium's userns/setuid sandbox.
export QTWEBENGINE_DISABLE_SANDBOX="${{QTWEBENGINE_DISABLE_SANDBOX:-1}}"
_CHROMIUM_EXTRA="--no-sandbox --disable-dev-shm-usage"
if ! compgen -G "/dev/dri/renderD*" >/dev/null 2>&1; then
    _CHROMIUM_EXTRA="$_CHROMIUM_EXTRA --disable-gpu --disable-gpu-compositing"
    export LIBGL_ALWAYS_SOFTWARE="${{LIBGL_ALWAYS_SOFTWARE:-1}}"
fi
export QTWEBENGINE_CHROMIUM_FLAGS="${{QTWEBENGINE_CHROMIUM_FLAGS:+$QTWEBENGINE_CHROMIUM_FLAGS }}$_CHROMIUM_EXTRA"

TORCH_BACKEND="${{STEPCOVNET_TORCH_BACKEND:-}}"
EXPLICIT_BACKEND=0
if [[ -n "$TORCH_BACKEND" ]]; then
    EXPLICIT_BACKEND=1
else
    TORCH_BACKEND="cpu"
fi
REINSTALL=0
EXTRA_ARGS=()

for arg in "$@"; do
    case "$arg" in
        --reinstall) REINSTALL=1 ;;
        --cpu) TORCH_BACKEND="cpu"; EXPLICIT_BACKEND=1 ;;
        --gpu) TORCH_BACKEND="auto"; EXPLICIT_BACKEND=1 ;;
        *) EXTRA_ARGS+=("$arg") ;;
    esac
done

BUNDLED_PY="$BUNDLE_DIR/usr/python/bin/python3"
BUNDLE_STAMP_FILE="$DATA_DIR/app/.stepcovnet-bundle-stamp"
STAMP_FILE="$DATA_DIR/.venv/.stepcovnet-stamp"
VENV_PY="$DATA_DIR/.venv/bin/python"
UV_BIN="$BUNDLE_DIR/bin/uv"

sync_bundle_metadata() {{
    rm -rf "$DATA_DIR/app"
    cp -R "$BUNDLE_DIR/app" "$DATA_DIR/app"
    if [[ -d "$BUNDLE_DIR/resources" ]]; then
        rm -rf "$DATA_DIR/resources"
        cp -R "$BUNDLE_DIR/resources" "$DATA_DIR/resources"
    fi
    printf '%s\\n' "{stamp}" > "$BUNDLE_STAMP_FILE"
}}

ensure_bundle_metadata() {{
    local cur_bundle=""
    if [[ -f "$BUNDLE_STAMP_FILE" ]]; then
        cur_bundle="$(cat "$BUNDLE_STAMP_FILE" 2>/dev/null || true)"
    fi
    if [[ ! -d "$DATA_DIR/app" || "$cur_bundle" != "{stamp}" ]]; then
        sync_bundle_metadata
    fi
}}

CURRENT_STAMP=""
if [[ -f "$STAMP_FILE" ]]; then
    CURRENT_STAMP="$(cat "$STAMP_FILE" 2>/dev/null || true)"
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
if [[ "$EXPLICIT_BACKEND" -eq 0 && "$REINSTALL" -eq 0 && -n "$OLD_BACKEND" ]]; then
    TORCH_BACKEND="$OLD_BACKEND"
fi
EXPECTED_STAMP="{stamp}_${{TORCH_BACKEND}}"
EXPECTED_REQ="{expected_req}"

# Fast path for self-contained AppImage: launch bundled Python + CPU PyTorch + PySide6
# directly offline unless an explicit GPU/custom overlay backend is active.
if [[ -x "$BUNDLED_PY" && "$TORCH_BACKEND" == "cpu" ]]; then
    if [[ "$REINSTALL" -eq 1 ]]; then
        sync_bundle_metadata
        rm -rf "$DATA_DIR/.venv"
    else
        ensure_bundle_metadata
        if [[ "$EXPLICIT_BACKEND" -eq 1 && -f "$STAMP_FILE" ]]; then
            printf '%s\\n' "$EXPECTED_STAMP" > "$STAMP_FILE"
        fi
    fi
    exec "$BUNDLED_PY" -m stepcovnet.desktop.launch --app-root "$DATA_DIR" ${{EXTRA_ARGS[@]+"${{EXTRA_ARGS[@]}}"}}
fi

_try_wheel_update() {{
    if [[ "$REINSTALL" -ne 0 || ! -x "$VENV_PY" || "$OLD_PY" != "{py_ver}" || "$OLD_BACKEND" != "$TORCH_BACKEND" || -z "$EXPECTED_REQ" || "$OLD_REQ" != "$EXPECTED_REQ" ]]; then
        return 1
    fi
    if "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$DATA_DIR/app/{wheel}" >/dev/null 2>&1; then
        printf '%s\\n' "$EXPECTED_STAMP" > "$STAMP_FILE"
        rm -rf "$DATA_DIR/cache/uv_cache"
        return 0
    fi
    return 1
}}

_can_incremental_deps_update() {{
    [[ "$REINSTALL" -eq 0 && -x "$VENV_PY" && "$OLD_PY" == "{py_ver}" && "$OLD_BACKEND" == "$TORCH_BACKEND" ]]
}}

_run_setup_steps() {{
    local log_file="${{1:-}}"
    local incremental=0
    if _can_incremental_deps_update; then
        incremental=1
    fi
    if [[ -n "$log_file" ]]; then
        : > "$log_file"
        if [[ "$incremental" -eq 1 ]]; then
            echo "55"; echo "# PyTorch ($TORCH_BACKEND)"
            if "$UV_BIN" pip install --python "$VENV_PY" --torch-backend "$TORCH_BACKEND" -r "$DATA_DIR/app/requirements-desktop.txt" >> "$log_file" 2>&1 && \
               (echo "85"; echo "# Launch"; "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$DATA_DIR/app/{wheel}" >> "$log_file" 2>&1); then
                printf '%s\\n' "$EXPECTED_STAMP" > "$STAMP_FILE"
                rm -rf "$DATA_DIR/cache/uv_cache"
                echo "100"; echo "# Launch"
                return 0
            fi
        fi
        echo "10"; echo "# Python {py_ver}"
        "$UV_BIN" python install {py_ver} >> "$log_file" 2>&1 || return $?
        echo "30"; echo "# Environment"
        "$UV_BIN" venv "$DATA_DIR/.venv" --python {py_ver} --clear >> "$log_file" 2>&1 || return $?
        echo "55"; echo "# PyTorch ($TORCH_BACKEND)"
        "$UV_BIN" pip install --python "$VENV_PY" --torch-backend "$TORCH_BACKEND" -r "$DATA_DIR/app/requirements-desktop.txt" >> "$log_file" 2>&1 || return $?
        echo "85"; echo "# Launch"
        "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$DATA_DIR/app/{wheel}" >> "$log_file" 2>&1 || return $?
        printf '%s\\n' "$EXPECTED_STAMP" > "$STAMP_FILE"
        rm -rf "$DATA_DIR/cache/uv_cache"
        echo "100"; echo "# Launch"
    else
        if [[ "$incremental" -eq 1 ]]; then
            echo "Updating {app_name}"
            echo "[1/2] PyTorch ($TORCH_BACKEND)"
            if "$UV_BIN" pip install --python "$VENV_PY" --torch-backend "$TORCH_BACKEND" -r "$DATA_DIR/app/requirements-desktop.txt" && \
               (echo "[2/2] Launch"; "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$DATA_DIR/app/{wheel}"); then
                printf '%s\\n' "$EXPECTED_STAMP" > "$STAMP_FILE"
                rm -rf "$DATA_DIR/cache/uv_cache"
                return 0
            fi
        fi
        echo "{app_name} Setup"
        echo "[1/4] Python {py_ver}"
        "$UV_BIN" python install {py_ver}
        echo "[2/4] Environment"
        "$UV_BIN" venv "$DATA_DIR/.venv" --python {py_ver} --clear
        echo "[3/4] PyTorch ($TORCH_BACKEND)"
        "$UV_BIN" pip install --python "$VENV_PY" --torch-backend "$TORCH_BACKEND" -r "$DATA_DIR/app/requirements-desktop.txt"
        echo "[4/4] Launch"
        "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$DATA_DIR/app/{wheel}"
        printf '%s\\n' "$EXPECTED_STAMP" > "$STAMP_FILE"
        rm -rf "$DATA_DIR/cache/uv_cache"
    fi
}}

_run_first_time_setup() {{
    local log_file="$DATA_DIR/cache/first_run_setup.log"
    if [[ ! -t 1 && ( -n "${{DISPLAY:-}}" || -n "${{WAYLAND_DISPLAY:-}}" ) ]]; then
        if command -v zenity >/dev/null 2>&1; then
            local status_file="$DATA_DIR/cache/.setup_rc"
            rm -f "$status_file"
            set +e
            (
                local sub_rc=0
                _run_setup_steps "$log_file" || sub_rc=$?
                echo "$sub_rc" > "$status_file"
            ) | env LD_LIBRARY_PATH="$STEPCOVNET_ORIG_LD_LIBRARY_PATH" zenity --progress --title="{app_name} Setup" --text="Python {py_ver}" --auto-close --no-cancel --width=360 2>/dev/null
            local rc=0
            if [[ -f "$status_file" ]]; then
                rc="$(cat "$status_file" 2>/dev/null || echo 1)"
                rm -f "$status_file"
            fi
            set -e
            if [[ "$rc" -ne 0 ]]; then
                env LD_LIBRARY_PATH="$STEPCOVNET_ORIG_LD_LIBRARY_PATH" zenity --error --title="{app_name} Setup" --text="Setup failed (exit $rc). Log: $log_file" --width=360 2>/dev/null || true
                exit "$rc"
            fi
            return 0
        fi
        local qdbus_bin=""
        for cand in qdbus6 qdbus-qt5 qdbus; do
            if command -v "$cand" >/dev/null 2>&1; then
                qdbus_bin="$cand"
                break
            fi
        done
        if command -v kdialog >/dev/null 2>&1 && [[ -n "$qdbus_bin" ]]; then
            local dbus_ref
            dbus_ref="$(env LD_LIBRARY_PATH="$STEPCOVNET_ORIG_LD_LIBRARY_PATH" kdialog --progressbar "{app_name} Setup" 4 2>/dev/null || true)"
            if [[ -n "$dbus_ref" ]]; then
                local step_rc=0
                : > "$log_file"
                set +e
                "$qdbus_bin" $dbus_ref setLabelText "Python {py_ver}" >/dev/null 2>&1 || true
                "$UV_BIN" python install {py_ver} >> "$log_file" 2>&1; step_rc=$?
                if [[ "$step_rc" -eq 0 ]]; then
                    "$qdbus_bin" $dbus_ref Set "" value 1 >/dev/null 2>&1 || true
                    "$qdbus_bin" $dbus_ref setLabelText "Environment" >/dev/null 2>&1 || true
                    "$UV_BIN" venv "$DATA_DIR/.venv" --python {py_ver} --clear >> "$log_file" 2>&1; step_rc=$?
                fi
                if [[ "$step_rc" -eq 0 ]]; then
                    "$qdbus_bin" $dbus_ref Set "" value 2 >/dev/null 2>&1 || true
                    "$qdbus_bin" $dbus_ref setLabelText "PyTorch ($TORCH_BACKEND)" >/dev/null 2>&1 || true
                    "$UV_BIN" pip install --python "$VENV_PY" --torch-backend "$TORCH_BACKEND" -r "$DATA_DIR/app/requirements-desktop.txt" >> "$log_file" 2>&1; step_rc=$?
                fi
                if [[ "$step_rc" -eq 0 ]]; then
                    "$qdbus_bin" $dbus_ref Set "" value 3 >/dev/null 2>&1 || true
                    "$qdbus_bin" $dbus_ref setLabelText "Launch" >/dev/null 2>&1 || true
                    "$UV_BIN" pip install --python "$VENV_PY" --no-deps --force-reinstall "$DATA_DIR/app/{wheel}" >> "$log_file" 2>&1; step_rc=$?
                fi
                "$qdbus_bin" $dbus_ref close >/dev/null 2>&1 || true
                set -e
                if [[ "$step_rc" -ne 0 ]]; then
                    env LD_LIBRARY_PATH="$STEPCOVNET_ORIG_LD_LIBRARY_PATH" kdialog --title "{app_name} Setup" --error "Setup failed (exit $step_rc). Log: $log_file" 2>/dev/null || true
                    exit "$step_rc"
                fi
                printf '%s\\n' "$EXPECTED_STAMP" > "$STAMP_FILE"
                return 0
            fi
        fi
    fi
    _run_setup_steps
}}

if [[ "$REINSTALL" -eq 1 || ! -x "$VENV_PY" || "$CURRENT_STAMP" != "$EXPECTED_STAMP" ]]; then
    sync_bundle_metadata
    if ! _try_wheel_update; then
        _run_first_time_setup
    fi
else
    ensure_bundle_metadata
fi

exec "$VENV_PY" -m stepcovnet.desktop.launch --app-root "$DATA_DIR" ${{EXTRA_ARGS[@]+"${{EXTRA_ARGS[@]}}"}}
"""


def _resolve_dmg_builder_cmd(
    tool_bin: str | None,
    *,
    dmg_root: pathlib.Path,
    dmg_path: pathlib.Path,
    volume_name: str = "StepCOVNet",
) -> list[str]:
    resolved = tool_bin
    if not resolved:
        if sys.platform == "darwin":
            resolved = shutil.which("hdiutil")
        if not resolved:
            resolved = shutil.which("xorriso")
    if not resolved:
        raise FileNotFoundError(
            "Neither hdiutil (macOS) nor xorriso (Linux) found on PATH to build .dmg."
        )
    if pathlib.Path(resolved).name.lower() == "hdiutil":
        return [
            resolved,
            "create",
            "-volname",
            volume_name,
            "-srcfolder",
            str(dmg_root),
            "-ov",
            "-format",
            "UDZO",
            str(dmg_path),
        ]
    return [
        resolved,
        "-as",
        "mkisofs",
        "-V",
        volume_name,
        "-no-pad",
        "-hfsplus",
        "-r",
        "-J",
        "-o",
        str(dmg_path),
        str(dmg_root),
    ]


def build_macos_dmg(
    *,
    staging_dir: pathlib.Path,
    output_dir: pathlib.Path,
    version: str,
    wheel_filename: str,
    python_version: str,
    stamp_id: str,
    icon_png: pathlib.Path | None = None,
    dmg_tool_bin: str | None = None,
    channel: str = "stable",
) -> UnixInstallerResult:
    """Assemble ``StepCOVNet.app`` and package it into a macOS ``.dmg`` disk image.

    Uses native Apple ``hdiutil create -format UDZO`` on macOS (producing a
    zlib-compressed UDIF ``koly`` image) or ``xorriso -as mkisofs -hfsplus`` on
    Linux when ``hdiutil`` is unavailable.

    Args:
        staging_dir: Unpacked ``macos-arm64`` portable bundle directory.
        output_dir: Destination directory for the ``.dmg`` and ``.dmg.sha256``.
        version: Package version string.
        wheel_filename: Bundled ``stepcovnet-*.whl`` filename.
        python_version: Python minor version installed on first run.
        stamp_id: Deterministic bundle stamp string.
        icon_png: Optional 512x512 PNG icon converted into ``AppIcon.icns``.
        dmg_tool_bin: Optional explicit path to ``hdiutil`` or ``xorriso``.

    Returns:
        :class:`UnixInstallerResult` with ``.dmg`` path, SHA-256, and byte size.

    Raises:
        FileNotFoundError: If ``staging_dir``, ``icon_png``, or the DMG builder is missing.
        RuntimeError: If the DMG builder fails or writes an empty image.
    """
    src_dir = staging_dir.resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"macOS staging directory not found: {src_dir}")

    safe_ver = portable_templates.validate_template_token(version, field_name="version")
    app_name = portable_templates.resolve_app_display_name(channel)
    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dmg_path = out_dir / f"StepCOVNet-{safe_ver}-macos-arm64.dmg"

    with tempfile.TemporaryDirectory(prefix="stepcovnet_dmg_") as tmp:
        dmg_root = pathlib.Path(tmp) / "dmg_root"
        app_bundle = dmg_root / f"{app_name}.app"
        contents = app_bundle / "Contents"
        macos_dir = contents / "MacOS"
        res_dir = contents / "Resources"
        bundle_dst = res_dir / "bundle"
        macos_dir.mkdir(parents=True)
        res_dir.mkdir(parents=True)

        shutil.copytree(src_dir, bundle_dst)
        license_compliance.copy_license_files(src_dir, res_dir)
        has_icon = False
        if icon_png is not None:
            build_icns_from_png(icon_png, res_dir / "AppIcon.icns")
            has_icon = True

        (contents / "PkgInfo").write_text("APPL????", encoding="utf-8")
        (contents / "Info.plist").write_text(
            render_macos_info_plist(
                version=safe_ver, has_icon=has_icon, channel=channel
            ),
            encoding="utf-8",
        )
        launcher_path = macos_dir / "StepCOVNet"
        launcher_path.write_text(
            render_macos_app_launcher(
                wheel_filename=wheel_filename,
                python_version=python_version,
                stamp_id=stamp_id,
                channel=channel,
            ),
            encoding="utf-8",
        )
        launcher_path.chmod(0o755)
        uv_bin = bundle_dst / "bin" / "uv"
        if uv_bin.is_file():
            uv_bin.chmod(0o755)

        (dmg_root / "Applications").symlink_to("/Applications")

        if dmg_path.exists():
            dmg_path.unlink()
        cmd = _resolve_dmg_builder_cmd(
            dmg_tool_bin,
            dmg_root=dmg_root,
            dmg_path=dmg_path,
            volume_name=app_name,
        )
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_BUILD_TIMEOUT_SEC,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"DMG build failed (exit {res.returncode}):\n"
                f"stdout: {res.stdout}\nstderr: {res.stderr}"
            )

    if not dmg_path.is_file() or dmg_path.stat().st_size == 0:
        raise RuntimeError(f"Expected non-empty macOS .dmg image at {dmg_path}")

    digest = _compute_sha256(dmg_path)
    sha256_path = dmg_path.with_suffix(".dmg.sha256")
    sha256_path.write_text(f"{digest}  {dmg_path.name}\n", encoding="utf-8")
    return UnixInstallerResult(
        platform_id="macos-arm64",
        artifact_path=dmg_path,
        sha256_path=sha256_path,
        artifact_sha256=digest,
        artifact_size_bytes=dmg_path.stat().st_size,
    )


def build_linux_appimage(
    *,
    staging_dir: pathlib.Path,
    output_dir: pathlib.Path,
    version: str,
    wheel_filename: str,
    python_version: str,
    stamp_id: str,
    icon_png: pathlib.Path | None = None,
    appimagetool_bin: str | None = None,
    bundle_runtime: bool = False,
    prune_runtime: bool = True,
    update_info: str | None = None,
    zsync_file_url: str | None = None,
    channel: str = "stable",
) -> UnixInstallerResult:
    """Assemble ``StepCOVNet.AppDir`` and compile ``StepCOVNet-<ver>-x86_64.AppImage``.

    Uses standard AppImage naming (omitting redundant ``linux``) and embeds
    Freedesktop ``stepcovnet.desktop`` plus AppStream
    ``net.stepcov.desktop.appdata.xml`` metadata. When ``bundle_runtime=True``,
    pre-installs a self-contained relocatable Python + CPU PyTorch + PySide6
    WebEngine runtime inside the AppDir so the AppImage launches offline
    without any first-run download.

    Runs with ``APPIMAGE_EXTRACT_AND_RUN=1`` and ``ARCH=x86_64`` so it works
    cleanly on headless GitHub Actions runners without FUSE.

    Args:
        staging_dir: Unpacked ``linux-x64`` portable bundle directory.
        output_dir: Destination directory for the ``.AppImage`` and ``.sha256``.
        version: Package version string.
        wheel_filename: Bundled ``stepcovnet-*.whl`` filename.
        python_version: Python minor version installed on first run.
        stamp_id: Deterministic bundle stamp string.
        icon_png: Optional PNG icon embedded as ``stepcovnet.png`` and ``.DirIcon``.
        appimagetool_bin: Optional explicit path to ``appimagetool``.
        bundle_runtime: Pre-install relocatable Python + CPU PyTorch + PySide6
            into ``AppDir/usr/python`` for instant offline startup.
        prune_runtime: Strip unused Qt libraries, translations, and test suites
            when ``bundle_runtime=True``.
        update_info: Optional AppImage update-information string passed via ``-u``.
        zsync_file_url: Optional ``--file-url`` / published asset filename written
            into the companion ``.zsync`` control file when ``update_info`` is set.

    Returns:
        :class:`UnixInstallerResult` with ``.AppImage`` path, SHA-256, size,
        and optional ``.zsync`` path.

    Raises:
        FileNotFoundError: If ``staging_dir``, ``icon_png``, ``appimagetool``,
            or required ``bundle_runtime`` inputs are missing.
        ValueError: If ``update_info`` is invalid or ``zsync_file_url`` is given
            without ``update_info``.
        RuntimeError: If ``appimagetool`` fails or writes an invalid ELF image.
    """
    src_dir = staging_dir.resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Linux staging directory not found: {src_dir}")

    clean_update_info = (
        appimage_zsync.validate_update_info(update_info)
        if update_info and update_info.strip()
        else None
    )
    clean_zsync_url: str | None = None
    zsync_url_is_http = False
    if zsync_file_url and zsync_file_url.strip():
        if clean_update_info is None:
            raise ValueError("zsync_file_url requires update_info to be set.")
        clean_zsync_url, zsync_url_is_http = appimage_zsync.validate_zsync_file_url(
            zsync_file_url
        )

    raw_tool_exe = appimagetool_bin or shutil.which("appimagetool")
    if not raw_tool_exe:
        raise FileNotFoundError(
            "appimagetool not found on PATH. Download appimagetool-x86_64.AppImage "
            "or pass --tool-bin to build the Linux .AppImage."
        )
    if (
        "/" in raw_tool_exe
        or "\\" in raw_tool_exe
        or pathlib.Path(raw_tool_exe).exists()
    ):
        tool_exe = str(pathlib.Path(raw_tool_exe).resolve())
    else:
        tool_exe = raw_tool_exe

    safe_ver = portable_templates.validate_template_token(version, field_name="version")
    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    appimage_path = out_dir / f"StepCOVNet-{safe_ver}-x86_64.AppImage"
    zsync_candidate = pathlib.Path(f"{appimage_path}.zsync")
    zsync_candidate.unlink(missing_ok=True)

    with tempfile.TemporaryDirectory(prefix="stepcovnet_appimage_") as tmp:
        appdir = pathlib.Path(tmp) / "StepCOVNet.AppDir"
        shutil.copytree(src_dir, appdir)
        license_compliance.copy_license_files(
            src_dir, appdir / "usr" / "share" / "licenses" / "stepcovnet"
        )

        desktop_text = render_linux_desktop_entry(version=safe_ver, channel=channel)
        (appdir / "stepcovnet.desktop").write_text(desktop_text, encoding="utf-8")
        apps_dir = appdir / "usr" / "share" / "applications"
        apps_dir.mkdir(parents=True, exist_ok=True)
        (apps_dir / "stepcovnet.desktop").write_text(desktop_text, encoding="utf-8")

        metainfo_dir = appdir / "usr" / "share" / "metainfo"
        metainfo_dir.mkdir(parents=True, exist_ok=True)
        is_nightly = portable_templates.normalize_release_channel(channel) == "nightly"
        appdata_filename = (
            "net.stepcov.desktop.nightly.appdata.xml"
            if is_nightly
            else "net.stepcov.desktop.appdata.xml"
        )
        (metainfo_dir / appdata_filename).write_text(
            linux_appimage_runtime.render_linux_appdata_xml(
                version=safe_ver, channel=channel
            ),
            encoding="utf-8",
        )

        apprun_path = appdir / "AppRun"
        apprun_path.write_text(
            render_linux_apprun(
                wheel_filename=wheel_filename,
                python_version=python_version,
                stamp_id=stamp_id,
                channel=channel,
            ),
            encoding="utf-8",
        )
        apprun_path.chmod(0o755)
        uv_bin = appdir / "bin" / "uv"
        if uv_bin.is_file():
            uv_bin.chmod(0o755)

        if bundle_runtime:
            resolved_uv: pathlib.Path | None = uv_bin if uv_bin.is_file() else None
            if resolved_uv is None:
                found_uv = shutil.which("uv")
                resolved_uv = pathlib.Path(found_uv) if found_uv else None
            if resolved_uv is None:
                raise FileNotFoundError(
                    "uv binary not found in staging bin/uv or PATH for --bundle-runtime."
                )
            linux_appimage_runtime.stage_bundled_python_runtime(
                appdir=appdir,
                uv_bin=resolved_uv,
                python_version=python_version,
                wheel_path=appdir / "app" / wheel_filename,
                requirements_path=appdir / "app" / "requirements-desktop.txt",
                prune=prune_runtime,
            )

        if icon_png is not None:
            resolved_png = icon_png.resolve()
            if not resolved_png.is_file():
                raise FileNotFoundError(f"PNG icon not found: {resolved_png}")
            shutil.copy2(resolved_png, appdir / "stepcovnet.png")
            icon_dir = (
                appdir / "usr" / "share" / "icons" / "hicolor" / "512x512" / "apps"
            )
            icon_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(resolved_png, icon_dir / "stepcovnet.png")
            (appdir / ".DirIcon").symlink_to("stepcovnet.png")

        env = dict(os.environ)
        env["APPIMAGE_EXTRACT_AND_RUN"] = "1"
        env["ARCH"] = "x86_64"
        tool_cmd = [tool_exe, "--no-appstream"]
        if clean_update_info is not None:
            tool_cmd.extend(["-u", clean_update_info])
            if clean_zsync_url is not None and zsync_url_is_http:
                tool_cmd.extend(["--file-url", clean_zsync_url])
        tool_cmd.extend([str(appdir), str(appimage_path)])
        res = subprocess.run(
            tool_cmd,
            cwd=out_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=_BUILD_TIMEOUT_SEC,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"appimagetool failed (exit {res.returncode}):\n"
                f"stdout: {res.stdout}\nstderr: {res.stderr}"
            )

    if not appimage_path.is_file() or appimage_path.read_bytes()[:4] != _ELF_MAGIC:
        raise RuntimeError(f"Expected valid ELF AppImage at {appimage_path}")
    appimage_path.chmod(appimage_path.stat().st_mode | 0o755)

    zsync_out: pathlib.Path | None = None
    if clean_update_info is not None:
        if clean_zsync_url is not None and not zsync_url_is_http:
            zsync_out = appimage_zsync.generate_zsync_file(
                appimage_path=appimage_path,
                zsync_path=zsync_candidate,
                target_filename=clean_zsync_url,
            )
        elif zsync_candidate.is_file():
            zsync_out = zsync_candidate

    digest = _compute_sha256(appimage_path)
    sha256_path = appimage_path.with_suffix(".AppImage.sha256")
    sha256_path.write_text(f"{digest}  {appimage_path.name}\n", encoding="utf-8")
    return UnixInstallerResult(
        platform_id="linux-x64",
        artifact_path=appimage_path,
        sha256_path=sha256_path,
        artifact_sha256=digest,
        artifact_size_bytes=appimage_path.stat().st_size,
        zsync_path=zsync_out,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``tools.release.unix_installers``.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        description="Build native macOS (.dmg) or Linux (.AppImage) single-file desktop packages."
    )
    parser.add_argument(
        "--platform",
        required=True,
        choices=("macos-arm64", "linux-x64"),
        help="Target Unix desktop platform ('macos-arm64' or 'linux-x64').",
    )
    parser.add_argument(
        "--staging-dir",
        required=True,
        help="Unpacked portable bundle directory for the target platform.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for the .dmg or .AppImage and companion .sha256.",
    )
    parser.add_argument(
        "--version",
        required=True,
        help="StepCOVNet package version (e.g. 2.1.0).",
    )
    parser.add_argument(
        "--wheel-filename",
        required=True,
        help="Bundled wheel filename under app/ (from bundle_manifest.json).",
    )
    parser.add_argument(
        "--python-version",
        default="3.13",
        help="Python minor version installed on first launch (default: 3.13).",
    )
    parser.add_argument(
        "--stamp-id",
        required=True,
        help="Deterministic bundle stamp_id from bundle_manifest.json.",
    )
    parser.add_argument(
        "--icon-png",
        default=None,
        help="Optional 512x512 PNG icon path.",
    )
    parser.add_argument(
        "--tool-bin",
        default=None,
        help="Optional explicit path to hdiutil/xorriso (macOS) or appimagetool (Linux).",
    )
    parser.add_argument(
        "--bundle-runtime",
        action="store_true",
        help="Pre-install relocatable Python + CPU PyTorch + PySide6 inside Linux AppDir.",
    )
    parser.add_argument(
        "--no-prune-runtime",
        action="store_true",
        help="Keep full unpruned Qt/test files when --bundle-runtime is enabled.",
    )
    parser.add_argument(
        "--update-info",
        default=None,
        help="Optional AppImage update-information string passed to appimagetool -u.",
    )
    parser.add_argument(
        "--zsync-file-url",
        default=None,
        help=(
            "Optional --file-url / published AppImage filename embedded in the "
            "companion .zsync file (requires --update-info)."
        ),
    )
    parser.add_argument(
        "--channel",
        default="stable",
        choices=("stable", "nightly"),
        help="Release channel ('nightly' brands desktop entry / Info.plist as StepCOVNet Nightly).",
    )
    return parser


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for building macOS ``.dmg`` or Linux ``.AppImage`` packages."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    icon_png = pathlib.Path(args.icon_png) if args.icon_png else None
    tool_bin = str(args.tool_bin) if args.tool_bin else None
    if args.platform == "macos-arm64":
        result = build_macos_dmg(
            staging_dir=pathlib.Path(args.staging_dir),
            output_dir=pathlib.Path(args.output_dir),
            version=str(args.version),
            wheel_filename=str(args.wheel_filename),
            python_version=str(args.python_version),
            stamp_id=str(args.stamp_id),
            icon_png=icon_png,
            dmg_tool_bin=tool_bin,
            channel=str(args.channel),
        )
    else:
        result = build_linux_appimage(
            staging_dir=pathlib.Path(args.staging_dir),
            output_dir=pathlib.Path(args.output_dir),
            version=str(args.version),
            wheel_filename=str(args.wheel_filename),
            python_version=str(args.python_version),
            stamp_id=str(args.stamp_id),
            icon_png=icon_png,
            appimagetool_bin=tool_bin,
            bundle_runtime=bool(args.bundle_runtime),
            prune_runtime=not bool(args.no_prune_runtime),
            update_info=str(args.update_info) if args.update_info else None,
            zsync_file_url=str(args.zsync_file_url) if args.zsync_file_url else None,
            channel=str(args.channel),
        )
    size_mb = result.artifact_size_bytes / (1024 * 1024)
    print(
        f"[unix_installers] Built {result.artifact_path.name} "
        f"({size_mb:.2f} MiB, sha256={result.artifact_sha256[:16]}...)"
    )
    return 0


__all__ = [
    "UnixInstallerResult",
    "build_icns_from_png",
    "build_linux_appimage",
    "build_macos_dmg",
    "build_parser",
    "main",
    "render_linux_apprun",
    "render_linux_desktop_entry",
    "render_macos_app_launcher",
    "render_macos_info_plist",
]


if __name__ == "__main__":
    raise SystemExit(main())
