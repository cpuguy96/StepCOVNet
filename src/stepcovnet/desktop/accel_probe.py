"""NVIDIA GPU probing, portable runtime detection, and stamp persistence."""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import typing

from stepcovnet.core import subprocess_utils

_NVIDIA_PROBE_TIMEOUT_SEC: float = 3.0
_OFFLINE_ENGINE_MODULES: tuple[str, ...] = (
    "torch",
    "torchaudio",
    "transformers",
    "librosa",
    "scipy",
)
_SAFE_STAMP_BACKEND_RE = re.compile(r"^[A-Za-z0-9._+-]+$")

_nvidia_gpu_cache_lock = threading.Lock()
_nvidia_gpu_cache_set: bool = False
_nvidia_gpu_cache_value: str | None = None


def reset_nvidia_gpu_cache() -> None:
    """Clear the cached ``nvidia-smi`` GPU probe result (used by tests)."""
    global _nvidia_gpu_cache_set, _nvidia_gpu_cache_value
    with _nvidia_gpu_cache_lock:
        _nvidia_gpu_cache_set = False
        _nvidia_gpu_cache_value = None


def detect_nvidia_gpu(*, force_refresh: bool = False) -> str | None:
    """Detect whether an NVIDIA GPU is present on the host via ``nvidia-smi``.

    Runs with ``CREATE_NO_WINDOW`` on Windows so probing never flashes a console
    window, and caches the result in-process.

    Args:
        force_refresh: Re-run ``nvidia-smi`` instead of returning cached state.

    Returns:
        Primary NVIDIA GPU model name string if detected, else ``None``.
    """
    global _nvidia_gpu_cache_set, _nvidia_gpu_cache_value
    with _nvidia_gpu_cache_lock:
        if _nvidia_gpu_cache_set and not force_refresh:
            return _nvidia_gpu_cache_value

    detected: str | None = None
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess_utils.run_hidden(
                [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=_NVIDIA_PROBE_TIMEOUT_SEC,
                check=False,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    cleaned = line.strip()
                    if cleaned:
                        detected = cleaned
                        break
        except (OSError, subprocess.SubprocessError):
            detected = None

    with _nvidia_gpu_cache_lock:
        _nvidia_gpu_cache_set = True
        _nvidia_gpu_cache_value = detected
    return detected


def resolve_portable_uv_bin(app_root: pathlib.Path) -> pathlib.Path | None:
    """Locate ``uv`` bundled under ``app_root/bin``, ``$STEPCOVNET_BUNDLE_ROOT/bin``, or ``PATH``.

    Args:
        app_root: Portable installation root directory.

    Returns:
        Resolved path to the ``uv`` executable, or ``None`` if unavailable.
    """
    exe_name = "uv.exe" if sys.platform == "win32" else "uv"
    bundled = app_root / "bin" / exe_name
    if bundled.is_file():
        return bundled.resolve()
    bundle_root = os.environ.get("STEPCOVNET_BUNDLE_ROOT", "").strip()
    if bundle_root:
        bundle_uv = pathlib.Path(bundle_root) / "bin" / exe_name
        if bundle_uv.is_file():
            return bundle_uv.resolve()
    on_path = shutil.which(exe_name) or shutil.which("uv")
    return pathlib.Path(on_path).resolve() if on_path else None


def resolve_bundled_python_bin() -> pathlib.Path | None:
    """Locate a read-only bundled AppImage Python interpreter when present.

    Returns:
        Resolved path to ``$STEPCOVNET_BUNDLE_ROOT/usr/python/bin/python3``, or
        ``None`` when not running from a self-contained AppImage bundle.
    """
    bundle_root = os.environ.get("STEPCOVNET_BUNDLE_ROOT", "").strip()
    if not bundle_root:
        return None
    cand = pathlib.Path(bundle_root) / "usr" / "python" / "bin" / "python3"
    return cand.resolve() if cand.is_file() else None


def is_offline_engine_installed() -> bool:
    """Return ``True`` when the local offline ML engine packages are installed.

    Uses ``importlib.util.find_spec`` so checking takes <1 ms and never imports
    heavy ML dependencies during Desktop Studio startup.

    Returns:
        ``True`` if PyTorch and all required audio/SSL inference dependencies
        are importable in the active Python environment.
    """
    for mod_name in _OFFLINE_ENGINE_MODULES:
        try:
            if importlib.util.find_spec(mod_name) is None:
                return False
        except (ImportError, ValueError):
            return False
    return True


def is_portable_runtime(app_root: pathlib.Path) -> bool:
    """Return ``True`` when running inside a portable bundle or self-contained AppImage.

    Checks for ``app/requirements-desktop.txt`` paired with either a writable
    ``.venv`` directory or a bundled AppImage Python interpreter.

    Args:
        app_root: Candidate portable installation root directory.

    Returns:
        ``True`` if portable runtime metadata and a manageable Python runtime exist.
    """
    req_file = app_root / "app" / "requirements-desktop.txt"
    venv_dir = app_root / ".venv"
    return req_file.is_file() and (
        venv_dir.is_dir() or resolve_bundled_python_bin() is not None
    )


def manifest_str(manifest: dict[str, typing.Any], key: str) -> str:
    """Return a trimmed string value for ``key`` in ``manifest``, else ``""``."""
    raw = manifest.get(key)
    return raw.strip() if isinstance(raw, str) else ""


def load_bundle_manifest(app_root: pathlib.Path) -> dict[str, typing.Any]:
    """Read ``app/bundle_manifest.json`` under ``app_root`` safely.

    Args:
        app_root: Portable installation root directory.

    Returns:
        Parsed manifest dictionary, or an empty dict if missing or invalid.
    """
    manifest_path = app_root / "app" / "bundle_manifest.json"
    try:
        if not manifest_path.is_file():
            return {}
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def write_portable_stamp(
    app_root: pathlib.Path, stamp_id: str, uv_backend: str
) -> bool:
    """Write ``<stamp_id>_<uv_backend>`` into ``.venv/.stepcovnet-stamp``.

    Args:
        app_root: Portable installation root directory.
        stamp_id: Non-empty bundle stamp identifier prefix.
        uv_backend: Validated ``uv --torch-backend`` value (e.g. ``"auto"`` or ``"cpu"``).

    Returns:
        ``True`` if the stamp file was written successfully, else ``False``.
    """
    clean_backend = str(uv_backend or "").strip()
    clean_stamp = str(stamp_id or "").strip()
    if not clean_stamp or not _SAFE_STAMP_BACKEND_RE.fullmatch(clean_backend):
        return False
    stamp_path = app_root / ".venv" / ".stepcovnet-stamp"
    try:
        stamp_path.parent.mkdir(parents=True, exist_ok=True)
        stamp_path.write_text(f"{clean_stamp}_{clean_backend}\n", encoding="ascii")
        return True
    except OSError:
        return False


def read_portable_stamp(app_root: pathlib.Path) -> str:
    """Return raw trimmed contents of ``.venv/.stepcovnet-stamp``, or ``""``.

    Args:
        app_root: Portable installation root directory.

    Returns:
        Trimmed stamp string, or ``""`` when absent or unreadable.
    """
    stamp_path = app_root / ".venv" / ".stepcovnet-stamp"
    if not stamp_path.is_file():
        return ""
    try:
        return stamp_path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def needs_fresh_overlay_venv(
    app_root: pathlib.Path,
    *,
    venv_py: pathlib.Path,
    manifest_stamp_id: str,
) -> bool:
    """Return ``True`` when the AppImage GPU overlay ``.venv`` must be rebuilt.

    Args:
        app_root: Portable installation root directory.
        venv_py: Expected path to the overlay venv Python interpreter.
        manifest_stamp_id: Bundle stamp prefix from ``app/bundle_manifest.json``.

    Returns:
        ``True`` if the overlay venv is missing or stamped for an older bundle.
    """
    if not venv_py.is_file():
        return True
    if not manifest_stamp_id:
        return False
    current = read_portable_stamp(app_root)
    return not current.startswith(f"{manifest_stamp_id}_")


def update_portable_stamp_backend(app_root: pathlib.Path, uv_backend: str) -> bool:
    """Update the trailing ``_<backend>`` suffix in ``.venv/.stepcovnet-stamp``.

    Args:
        app_root: Portable installation root directory.
        uv_backend: Target ``uv --torch-backend`` value (``"auto"`` or ``"cpu"``).

    Returns:
        ``True`` if an existing stamp file was updated cleanly.
    """
    clean_backend = str(uv_backend or "").strip()
    if not _SAFE_STAMP_BACKEND_RE.fullmatch(clean_backend):
        return False
    stamp_path = app_root / ".venv" / ".stepcovnet-stamp"
    if not stamp_path.is_file():
        return False
    try:
        current = stamp_path.read_text(encoding="utf-8").strip()
        if "_" not in current:
            return False
        prefix = current.rsplit("_", 1)[0]
        stamp_path.write_text(f"{prefix}_{clean_backend}\n", encoding="ascii")
        return True
    except OSError:
        return False


__all__ = [
    "detect_nvidia_gpu",
    "is_offline_engine_installed",
    "is_portable_runtime",
    "load_bundle_manifest",
    "manifest_str",
    "needs_fresh_overlay_venv",
    "read_portable_stamp",
    "reset_nvidia_gpu_cache",
    "resolve_bundled_python_bin",
    "resolve_portable_uv_bin",
    "update_portable_stamp_backend",
    "write_portable_stamp",
]
