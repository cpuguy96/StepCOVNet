"""macOS ``.app`` bundle templates, ``.icns`` builder, and DMG command resolver."""

from __future__ import annotations

import collections.abc
import pathlib
import shutil
import struct
import sys

from tools.release import portable_templates

_PNG_MAGIC: bytes = b"\x89PNG\r\n\x1a\n"
_ICNS_TYPE_512: bytes = b"ic09"
_ICNS_EXPECTED_DIM: int = 512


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
        channel: Release channel (``"stable"`` or ``"nightly"``).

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


def resolve_dmg_builder_cmd(
    tool_bin: str | None,
    *,
    dmg_root: pathlib.Path,
    dmg_path: pathlib.Path,
    volume_name: str = "StepCOVNet",
    platform: str | None = None,
    which_fn: collections.abc.Callable[[str], str | None] | None = None,
) -> list[str]:
    """Build the ``hdiutil`` or ``xorriso`` CLI arguments for macOS ``.dmg`` creation.

    Args:
        tool_bin: Optional explicit path to ``hdiutil`` or ``xorriso``.
        dmg_root: Directory containing the staged ``.app`` bundle and Applications link.
        dmg_path: Destination ``.dmg`` image path.
        volume_name: Mounted volume label shown in Finder.
        platform: Optional platform string override (defaults to ``sys.platform``).
        which_fn: Optional binary lookup callable (defaults to ``shutil.which``).

    Returns:
        Argument vector ready for :func:`subprocess.run`.

    Raises:
        FileNotFoundError: If neither ``hdiutil`` nor ``xorriso`` is available.
    """
    active_platform = sys.platform if platform is None else platform
    lookup = shutil.which if which_fn is None else which_fn
    resolved = tool_bin
    if not resolved:
        if active_platform == "darwin":
            resolved = lookup("hdiutil")
        if not resolved:
            resolved = lookup("xorriso")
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


__all__ = [
    "build_icns_from_png",
    "render_macos_app_launcher",
    "render_macos_info_plist",
    "resolve_dmg_builder_cmd",
]
