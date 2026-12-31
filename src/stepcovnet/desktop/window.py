"""Native pywebview shell, JS bridge, dark titlebar, and browser fallback."""

from __future__ import annotations

import collections.abc
import contextlib
import ctypes
import importlib
import json
import os
import pathlib
import sys
import threading
import typing
import webbrowser

from stepcovnet.desktop import api as desktop_api
from stepcovnet.desktop import launch as desktop_launch
from stepcovnet.desktop import sm as desktop_sm
from stepcovnet.desktop import state as desktop_state
from stepcovnet.desktop import updates as desktop_updates
from stepcovnet.generator import preset_sync, presets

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
WINDOW_BG_HEX = "#06080C"
MIN_WINDOW_SIZE: tuple[int, int] = (940, 640)

_AUDIO_FILE_TYPES = ("Audio files (*.mp3;*.wav;*.ogg;*.flac;*.m4a)", "All files (*.*)")
_MODEL_FILE_TYPES = ("PyTorch models (*.pt)", "All files (*.*)")
_IMAGE_FILE_TYPES = ("Image files (*.png;*.jpg;*.jpeg;*.webp;*.gif)", "All files (*.*)")
_ZIP_FILE_TYPES = ("ZIP archives (*.zip)", "All files (*.*)")

_DROP_BRIDGE_JS = """
(function() {
  if (window.__stepcovnetDropBound) return;
  window.__stepcovnetDropBound = true;
  document.addEventListener("dragover", function(e) { e.preventDefault(); });
  document.addEventListener("drop", function(e) {
    e.preventDefault();
    var files = (e.dataTransfer && e.dataTransfer.files) || [];
    var paths = [];
    for (var i = 0; i < files.length; i++) {
      var p = files[i].pywebviewFullPath || files[i].path || "";
      if (p) paths.push(p);
    }
    if (paths.length && window.pywebview && window.pywebview.api) {
      window.pywebview.api.register_dropped_paths(paths).then(function(res) {
        window.dispatchEvent(new CustomEvent("stepcovnet:files-dropped", { detail: res }));
      });
    }
  });
})();
"""


def _require_webview() -> typing.Any:
    """Import ``pywebview`` lazily so headless/minimal installs still work."""
    return importlib.import_module("webview")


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


_CTYPES_FUNC_TYPE = getattr(ctypes, "_CFuncPtr", ())


def _is_ctypes_func(fn: object) -> bool:
    return bool(_CTYPES_FUNC_TYPE) and isinstance(fn, _CTYPES_FUNC_TYPE)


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


class NativeBridge:
    """JS-callable native dialog and drag-drop bridge exposed via ``pywebview``."""

    def __init__(
        self,
        state: desktop_state.DesktopState,
        *,
        window_getter: collections.abc.Callable[[], typing.Any] | None = None,
        webview_mod: typing.Any = None,
    ) -> None:
        self._state = state
        self._window_getter = window_getter
        self._webview_mod = webview_mod

    def _window(self) -> typing.Any:
        return self._window_getter() if self._window_getter is not None else None

    def _dialog_enum(self, name: str, fallback: int) -> typing.Any:
        wv = self._webview_mod
        file_dialog = getattr(wv, "FileDialog", None) if wv is not None else None
        if file_dialog is not None and hasattr(file_dialog, name):
            return getattr(file_dialog, name)
        return getattr(wv, name, fallback) if wv is not None else fallback

    def _first_path(self, result: typing.Any) -> str:
        if not result:
            return ""
        if isinstance(result, str):
            return result
        if isinstance(result, (list, tuple)) and result:
            return str(result[0] or "")
        return ""

    def pick_audio_file(self) -> str:
        """Open a single audio file picker dialog."""
        win = self._window()
        if win is None:
            return ""
        dlg_type = self._dialog_enum("OPEN", 10)
        res = win.create_file_dialog(
            dlg_type, allow_multiple=False, file_types=_AUDIO_FILE_TYPES
        )
        return self._first_path(res)

    def pick_audio_files(self) -> list[str]:
        """Open a multi-select audio file picker dialog."""
        win = self._window()
        if win is None:
            return []
        dlg_type = self._dialog_enum("OPEN", 10)
        res = win.create_file_dialog(
            dlg_type, allow_multiple=True, file_types=_AUDIO_FILE_TYPES
        )
        if not res:
            return []
        return [str(p) for p in res if p]

    def pick_folder(self, title: str = "Choose folder") -> str:  # noqa: ARG002
        """Open a native folder picker dialog."""
        win = self._window()
        if win is None:
            return ""
        dlg_type = self._dialog_enum("FOLDER", 20)
        res = win.create_file_dialog(dlg_type)
        return self._first_path(res)

    def pick_model_file(self) -> str:
        """Open a PyTorch ``.pt`` model checkpoint picker dialog."""
        win = self._window()
        if win is None:
            return ""
        dlg_type = self._dialog_enum("OPEN", 10)
        res = win.create_file_dialog(
            dlg_type, allow_multiple=False, file_types=_MODEL_FILE_TYPES
        )
        return self._first_path(res)

    def pick_image_file(self) -> str:
        """Open a cover art image picker dialog."""
        win = self._window()
        if win is None:
            return ""
        dlg_type = self._dialog_enum("OPEN", 10)
        res = win.create_file_dialog(
            dlg_type, allow_multiple=False, file_types=_IMAGE_FILE_TYPES
        )
        return self._first_path(res)

    def save_zip_dialog(self, default_name: str = "chart.zip") -> str:
        """Open a native Save As dialog for exporting a ``.zip`` chart archive."""
        win = self._window()
        if win is None:
            return ""
        dlg_type = self._dialog_enum("SAVE", 30)
        res = win.create_file_dialog(
            dlg_type, save_filename=default_name, file_types=_ZIP_FILE_TYPES
        )
        return self._first_path(res)

    def reveal_path(self, path: str) -> dict[str, typing.Any]:
        """Reveal a file or directory in the OS file manager."""
        clean = str(path or "").strip()
        if not clean:
            return {"ok": False, "error": "Empty path."}
        ok = desktop_api.reveal_in_file_manager(clean)
        return {"ok": ok} if ok else {"ok": False, "error": "Path could not be opened."}

    def register_dropped_paths(
        self, paths: collections.abc.Sequence[str]
    ) -> dict[str, list[str]]:
        """Validate native drag-and-drop paths and whitelist files in MediaRegistry."""
        accepted_paths: list[str] = []
        media_ids: list[str] = []
        for raw in paths or ():
            clean = str(raw or "").strip()
            if not clean:
                continue
            p = pathlib.Path(clean)
            if p.is_file():
                if p.suffix.lower() not in desktop_sm.SUPPORTED_AUDIO_EXTENSIONS:
                    continue
                resolved = p.resolve()
                accepted_paths.append(str(resolved))
                media_ids.append(self._state.media.register(resolved))
            elif p.is_dir():
                accepted_paths.append(str(p.resolve()))
        return {"paths": accepted_paths, "media_ids": media_ids}


def _try_extract_hwnd(window: typing.Any) -> int:
    """Best-effort extraction of the native HWND from a ``pywebview`` window."""
    native = getattr(window, "native", None)
    handle = getattr(native, "Handle", None)
    if handle is None:
        return 0
    with contextlib.suppress(TypeError, ValueError):
        return int(handle.ToInt64() if hasattr(handle, "ToInt64") else handle)
    return 0


def _dispatch_dropped_files(window: typing.Any, payload: dict[str, list[str]]) -> None:
    """Push a ``stepcovnet:files-dropped`` CustomEvent into the WebView DOM."""
    script = (
        "window.dispatchEvent(new CustomEvent('stepcovnet:files-dropped', "
        f"{{detail: {json.dumps(payload)}}}));"
    )
    with contextlib.suppress(Exception):
        window.evaluate_js(script)


def compute_initial_window_bounds(
    width: int,
    height: int,
    *,
    min_size: tuple[int, int] = MIN_WINDOW_SIZE,
    screen_size: tuple[int, int] | None = None,
) -> tuple[int, int, tuple[int, int]]:
    """Clamp initial window size and minimum bounds to fit compact displays.

    Keeps full desktop defaults on standard monitors while preventing clipping
    on compact Linux displays (e.g. 800x600 Xvfb or handheld screens).

    Args:
        width: Desired initial window width in pixels.
        height: Desired initial window height in pixels.
        min_size: Desired ``(min_width, min_height)`` constraint.
        screen_size: Optional ``(screen_width, screen_height)`` of the primary display.

    Returns:
        Tuple ``(fit_width, fit_height, (fit_min_width, fit_min_height))``.
    """
    fit_w = max(320, int(width))
    fit_h = max(240, int(height))
    min_w, min_h = max(320, int(min_size[0])), max(240, int(min_size[1]))
    if screen_size is not None:
        sw, sh = int(screen_size[0]), int(screen_size[1])
        if sw > 0 and sh > 0:
            max_w = max(320, sw - 4)
            max_h = max(240, sh - 30)
            fit_w = min(fit_w, max_w)
            fit_h = min(fit_h, max_h)
            min_w = min(min_w, fit_w)
            min_h = min(min_h, fit_h)
    return (fit_w, fit_h, (min_w, min_h))


def _detect_primary_screen_size(webview_mod: typing.Any) -> tuple[int, int] | None:
    """Read primary display dimensions from ``pywebview.screens`` on Linux when available."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        screens = getattr(webview_mod, "screens", None)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(screens, (list, tuple)) or not screens:
        return None
    primary = screens[0]
    sw = getattr(primary, "width", None)
    sh = getattr(primary, "height", None)
    if (
        isinstance(sw, int)
        and not isinstance(sw, bool)
        and isinstance(sh, int)
        and not isinstance(sh, bool)
        and sw > 0
        and sh > 0
    ):
        return (sw, sh)
    return None


def launch_desktop_studio(
    *,
    app_root: str | pathlib.Path | None = None,
    ui_dist_dir: str | pathlib.Path | None = None,
    prefer_browser: bool = False,
) -> int:
    """Launch StepCOVNet Desktop Studio in a native WebView (or browser fallback).

    Starts the localhost :class:`desktop_api.DesktopApiServer`, attempts to open
    a dark-chrome ``pywebview`` window with native drag-and-drop and dialogs, and
    falls back cleanly to the system browser when ``pywebview`` is unavailable or
    cannot initialize.

    Args:
        app_root: Optional portable/repo root override.
        ui_dist_dir: Optional directory containing built Studio web assets.
        prefer_browser: Skip ``pywebview`` and open directly in the default browser.

    Returns:
        Process exit code (``0`` after clean shutdown).
    """
    state = desktop_state.DesktopState(app_root=app_root)
    server = desktop_api.DesktopApiServer(state=state, ui_dist_dir=ui_dist_dir)
    server.start()
    if preset_sync.is_auto_update_presets_enabled():
        threading.Thread(
            target=desktop_launch.refresh_remote_presets,
            args=(state.app_root,),
            daemon=True,
            name="stepcovnet-preset-refresh",
        ).start()
    window_ref: list[typing.Any] = []
    icon_handles: list[int] = []

    try:
        if not prefer_browser:
            try:
                release_channel = desktop_updates.resolve_release_channel(
                    state.app_root
                )
                apply_windows_app_user_model_id(
                    resolve_windows_app_user_model_id(release_channel)
                )
                icon_path = resolve_window_icon_path(state.app_root)
                webview = _require_webview()
                prefs = state.prefs
                bridge = NativeBridge(
                    state,
                    window_getter=lambda: window_ref[0] if window_ref else None,
                    webview_mod=webview,
                )
                fit_w, fit_h, fit_min = compute_initial_window_bounds(
                    prefs.window_width,
                    prefs.window_height,
                    min_size=MIN_WINDOW_SIZE,
                    screen_size=_detect_primary_screen_size(webview),
                )
                create_kwargs: dict[str, typing.Any] = {
                    "width": fit_w,
                    "height": fit_h,
                    "min_size": fit_min,
                    "background_color": WINDOW_BG_HEX,
                    "js_api": bridge,
                }
                if prefs.window_x is not None and prefs.window_y is not None:
                    create_kwargs["x"] = prefs.window_x
                    create_kwargs["y"] = prefs.window_y
                window = webview.create_window(
                    resolve_window_title(release_channel), server.url, **create_kwargs
                )
                window_ref.append(window)

                def _close_window() -> None:
                    if hasattr(window, "destroy"):
                        with contextlib.suppress(Exception):
                            window.destroy()

                state.set_close_window_callback(_close_window)

                def _on_loaded() -> None:
                    hwnd = _try_extract_hwnd(window)
                    if hwnd:
                        apply_windows_dark_titlebar(hwnd)
                        if icon_path is not None:
                            old_handles = list(icon_handles)
                            h_big, h_small = apply_windows_window_icon(hwnd, icon_path)
                            new_handles = [h for h in (h_big, h_small) if h]
                            if new_handles:
                                icon_handles[:] = new_handles
                                if old_handles:
                                    destroy_windows_icons(old_handles)
                    if not _bind_native_drop():
                        with contextlib.suppress(Exception):
                            window.evaluate_js(_DROP_BRIDGE_JS)

                def _on_closing() -> None:
                    patch: dict[str, typing.Any] = {}
                    for attr, key in (
                        ("width", "window_width"),
                        ("height", "window_height"),
                        ("x", "window_x"),
                        ("y", "window_y"),
                    ):
                        val = getattr(window, attr, None)
                        if isinstance(val, int) and not isinstance(val, bool):
                            patch[key] = val
                    if patch:
                        with contextlib.suppress(OSError, ValueError):
                            state.update_prefs(patch)

                def _bind_native_drop() -> bool:
                    dom = getattr(window, "dom", None)
                    doc = getattr(dom, "document", None)
                    events = getattr(doc, "events", None)
                    if events is None or not hasattr(events, "drop"):
                        return False

                    def _handle_drop(event: typing.Any) -> None:
                        data_transfer = (
                            event.get("dataTransfer") if isinstance(event, dict) else {}
                        )
                        files = (
                            data_transfer.get("files", [])
                            if isinstance(data_transfer, dict)
                            else []
                        )
                        raw_paths = [
                            str(f.get("pywebviewFullPath", ""))
                            for f in files
                            if isinstance(f, dict) and f.get("pywebviewFullPath")
                        ]
                        if raw_paths:
                            res = bridge.register_dropped_paths(raw_paths)
                            _dispatch_dropped_files(window, res)

                    events.drop += _handle_drop
                    return True

                if hasattr(window, "events"):
                    if hasattr(window.events, "loaded"):
                        window.events.loaded += _on_loaded
                    if hasattr(window.events, "closing"):
                        window.events.closing += _on_closing

                start_kwargs: dict[str, typing.Any] = {"debug": False}
                if icon_path is not None:
                    start_kwargs["icon"] = str(icon_path)
                webview.start(**start_kwargs)
                return 0
            except Exception as exc:  # noqa: BLE001
                state.set_close_window_callback(None)
                print(
                    f"[stepcovnet-desktop] WebView unavailable ({exc}); "
                    f"opening browser at {server.url}",
                    file=sys.stderr,
                )

        try:
            state.set_close_window_callback(server.stop_event.set)
            webbrowser.open(server.url)
            while not server.stop_event.wait(0.25):
                pass
        except KeyboardInterrupt:
            pass
        return 0
    finally:
        state.set_close_window_callback(None)
        destroy_windows_icons(icon_handles)
        server.stop()


__all__ = [
    "DWMWA_CAPTION_COLOR",
    "DWMWA_USE_IMMERSIVE_DARK_MODE",
    "ICON_BIG",
    "ICON_SMALL",
    "IMAGE_ICON",
    "LR_LOADFROMFILE",
    "MIN_WINDOW_SIZE",
    "NIGHTLY_WINDOW_TITLE",
    "NativeBridge",
    "OBSIDIAN_COLOR_BGR",
    "SM_CXICON",
    "SM_CXSMICON",
    "SM_CYICON",
    "SM_CYSMICON",
    "WINDOWS_APP_USER_MODEL_ID",
    "WINDOWS_NIGHTLY_APP_USER_MODEL_ID",
    "WINDOW_BG_HEX",
    "WINDOW_TITLE",
    "WM_SETICON",
    "apply_windows_app_user_model_id",
    "apply_windows_dark_titlebar",
    "apply_windows_window_icon",
    "compute_initial_window_bounds",
    "destroy_windows_icons",
    "launch_desktop_studio",
    "resolve_window_icon_path",
    "resolve_window_title",
    "resolve_windows_app_user_model_id",
]
