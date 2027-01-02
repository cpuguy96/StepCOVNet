"""Linux AppImage Freedesktop ``.desktop`` and ``AppRun`` script templates."""

from __future__ import annotations

from tools.release import portable_templates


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


__all__ = [
    "render_linux_apprun",
    "render_linux_desktop_entry",
]
