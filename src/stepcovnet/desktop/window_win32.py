"""Win32 dark titlebar, taskbar AppUserModelID, and window icon helpers."""

from __future__ import annotations

import collections.abc
import ctypes
import os
import pathlib
import sys

from stepcovnet.desktop import api as desktop_api
from stepcovnet.generator import presets

DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_CAPTION_COLOR = 35
OBSIDIAN_COLOR_BGR = 0x000C0806  # BGR representation of #06080C
WINDOWS_APP_USER_MODEL_ID = "net.stepcov.desktop"
WINDOWS_NIGHTLY_APP_USER_MODEL_ID = "net.stepcov.desktop.nightly"
WM_SETICON = 0x0080
ICON_SMALL = 0
ICON_BIG = 1
IMAGE_ICON = 1
LR_LOADFROMFILE = 0x0010
SM_CXICON = 11
SM_CYICON = 12
SM_CXSMICON = 49
SM_CYSMICON = 50
WINDOW_TITLE = "StepCOVNet"
NIGHTLY_WINDOW_TITLE = "StepCOVNet Nightly"

_CTYPES_FUNC_TYPE = getattr(ctypes, "_CFuncPtr", ())


def _is_ctypes_func(fn: object) -> bool:
    """Return ``True`` when ``fn`` is a real ``ctypes`` foreign function pointer."""
    return bool(_CTYPES_FUNC_TYPE) and isinstance(fn, _CTYPES_FUNC_TYPE)


def resolve_window_icon_path(
    app_root: str | pathlib.Path | None = None,
) -> pathlib.Path | None:
    """Locate the native StepCOVNet application icon for window and taskbar chrome.

    Searches ``app_root/resources/``, ``STEPCOVNET_APP_ROOT/resources/``, the
    repository ``resources/`` directory, and ``ui_dist/``, preferring
    ``.ico`` on Windows and ``.png`` on POSIX platforms.

    Args:
        app_root: Optional portable or repository root directory.

    Returns:
        Resolved path to an existing icon file, or ``None`` if unavailable.
    """
    roots: list[pathlib.Path] = []
    if app_root is not None and str(app_root).strip():
        roots.append(pathlib.Path(app_root))
    env_root = os.environ.get(presets.APP_ROOT_ENV_VAR, "").strip()
    if env_root:
        roots.append(pathlib.Path(env_root))
    roots.append(presets.repo_root())
    roots.append(desktop_api.DEFAULT_UI_DIST_DIR)

    rel_names = (
        ("resources/icon.ico", "icon.ico", "resources/icon.png", "icon.png")
        if sys.platform == "win32"
        else ("resources/icon.png", "icon.png", "resources/icon.ico", "icon.ico")
    )
    seen: set[pathlib.Path] = set()
    for base in roots:
        for rel in rel_names:
            cand = base / rel
            if cand in seen:
                continue
            seen.add(cand)
            if cand.is_file():
                return cand.resolve()
    return None


def resolve_window_title(release_channel: str = "stable") -> str:
    """Return the native window title for ``release_channel``."""
    return (
        NIGHTLY_WINDOW_TITLE
        if str(release_channel or "").strip().lower() == "nightly"
        else WINDOW_TITLE
    )


def resolve_windows_app_user_model_id(release_channel: str = "stable") -> str:
    """Return the Win32 Taskbar AppUserModelID for ``release_channel``."""
    return (
        WINDOWS_NIGHTLY_APP_USER_MODEL_ID
        if str(release_channel or "").strip().lower() == "nightly"
        else WINDOWS_APP_USER_MODEL_ID
    )


def apply_windows_app_user_model_id(
    app_id: str = WINDOWS_APP_USER_MODEL_ID,
) -> bool:
    """Bind the Win32 process AppUserModelID so Windows taskbar uses StepCOVNet's identity.

    Must be called before creating the native window so Windows does not group
    or icon-stamp the window under ``python.exe``.

    Args:
        app_id: Explicit AppUserModelID string (default ``"net.stepcov.desktop"``).

    Returns:
        ``True`` if ``SetCurrentProcessExplicitAppUserModelID`` succeeded.
    """
    if sys.platform != "win32" or not str(app_id).strip():
        return False
    try:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return False
        fn = windll.shell32.SetCurrentProcessExplicitAppUserModelID
        if _is_ctypes_func(fn):
            fn.argtypes = [ctypes.c_wchar_p]
            fn.restype = ctypes.c_long
        return int(fn(str(app_id))) == 0
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def destroy_windows_icons(handles: collections.abc.Sequence[int]) -> None:
    """Release Win32 ``HICON`` handles returned by :func:`apply_windows_window_icon`.

    Args:
        handles: Sequence of non-zero Win32 icon handle integers to destroy.
    """
    if sys.platform != "win32" or not handles:
        return
    try:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return
        destroy_fn = windll.user32.DestroyIcon
        if _is_ctypes_func(destroy_fn):
            destroy_fn.argtypes = [ctypes.c_void_p]
            destroy_fn.restype = ctypes.c_int
        for hicon in handles:
            if hicon:
                destroy_fn(hicon)
    except (AttributeError, OSError, TypeError, ValueError):
        return


def apply_windows_window_icon(
    hwnd: int,
    icon_path: str | pathlib.Path,
) -> tuple[int, int]:
    """Load multi-resolution ``.ico`` handles and bind them via Win32 ``WM_SETICON``.

    Sets both ``ICON_BIG`` (taskbar / Alt-Tab) and ``ICON_SMALL`` (caption bar)
    using system icon dimensions so the StepCOVNet icon renders crisply at any DPI.
    Callers should release returned handles with :func:`destroy_windows_icons`
    once the window closes.

    Args:
        hwnd: Native Win32 window handle integer.
        icon_path: Path to a ``.ico`` icon file on disk.

    Returns:
        Tuple ``(hicon_big, hicon_small)`` of Win32 icon handles (``0`` if unset).
    """
    if sys.platform != "win32" or not hwnd:
        return (0, 0)
    path = pathlib.Path(icon_path)
    if path.suffix.lower() != ".ico" or not path.is_file():
        return (0, 0)
    h_big = 0
    h_small = 0
    try:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return (0, 0)
        user32 = windll.user32
        load_img = user32.LoadImageW
        send_msg = user32.SendMessageW
        get_metric = user32.GetSystemMetrics
        if _is_ctypes_func(get_metric):
            get_metric.argtypes = [ctypes.c_int]
            get_metric.restype = ctypes.c_int
        if _is_ctypes_func(load_img):
            load_img.argtypes = [
                ctypes.c_void_p,
                ctypes.c_wchar_p,
                ctypes.c_uint,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint,
            ]
            load_img.restype = ctypes.c_void_p
        if _is_ctypes_func(send_msg):
            send_msg.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_size_t,
                ctypes.c_ssize_t,
            ]
            send_msg.restype = ctypes.c_ssize_t
        big_cx = int(get_metric(SM_CXICON)) or 32
        big_cy = int(get_metric(SM_CYICON)) or 32
        small_cx = int(get_metric(SM_CXSMICON)) or 16
        small_cy = int(get_metric(SM_CYSMICON)) or 16
        h_big = int(
            load_img(None, str(path), IMAGE_ICON, big_cx, big_cy, LR_LOADFROMFILE) or 0
        )
        h_small = int(
            load_img(None, str(path), IMAGE_ICON, small_cx, small_cy, LR_LOADFROMFILE)
            or 0
        )
        if h_big:
            send_msg(hwnd, WM_SETICON, ICON_BIG, h_big)
        if h_small:
            send_msg(hwnd, WM_SETICON, ICON_SMALL, h_small)
        return (h_big, h_small)
    except (AttributeError, OSError, TypeError, ValueError):
        destroy_windows_icons([h for h in (h_big, h_small) if h])
        return (0, 0)


def apply_windows_dark_titlebar(hwnd: int) -> bool:
    """Enable Windows immersive dark mode and obsidian caption color on ``hwnd``.

    Safely returns ``False`` on non-Windows platforms or older Windows builds.

    Args:
        hwnd: Native Win32 window handle integer.

    Returns:
        ``True`` if both DWM attributes were applied successfully.
    """
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        dwmapi = getattr(ctypes, "windll", None)
        if dwmapi is None:
            return False
        fn = dwmapi.dwmapi.DwmSetWindowAttribute
        dark_flag = ctypes.c_int(1)
        caption_bgr = ctypes.c_int(OBSIDIAN_COLOR_BGR)
        rc1 = int(
            fn(
                hwnd,
                DWMWA_USE_IMMERSIVE_DARK_MODE,
                ctypes.byref(dark_flag),
                ctypes.sizeof(dark_flag),
            )
        )
        rc2 = int(
            fn(
                hwnd,
                DWMWA_CAPTION_COLOR,
                ctypes.byref(caption_bgr),
                ctypes.sizeof(caption_bgr),
            )
        )
        return rc1 == 0 and rc2 == 0
    except (AttributeError, OSError, TypeError, ValueError):
        return False


__all__ = [
    "DWMWA_CAPTION_COLOR",
    "DWMWA_USE_IMMERSIVE_DARK_MODE",
    "ICON_BIG",
    "ICON_SMALL",
    "IMAGE_ICON",
    "LR_LOADFROMFILE",
    "NIGHTLY_WINDOW_TITLE",
    "OBSIDIAN_COLOR_BGR",
    "SM_CXICON",
    "SM_CXSMICON",
    "SM_CYICON",
    "SM_CYSMICON",
    "WINDOWS_APP_USER_MODEL_ID",
    "WINDOWS_NIGHTLY_APP_USER_MODEL_ID",
    "WINDOW_TITLE",
    "WM_SETICON",
    "apply_windows_app_user_model_id",
    "apply_windows_dark_titlebar",
    "apply_windows_window_icon",
    "destroy_windows_icons",
    "resolve_window_icon_path",
    "resolve_window_title",
    "resolve_windows_app_user_model_id",
]
