"""Native pywebview shell, JS bridge, dark titlebar, and browser fallback."""

from __future__ import annotations

import collections.abc
import contextlib
import ctypes
import importlib
import json
import pathlib
import sys
import typing
import webbrowser

from stepcovnet.generator import desktop_api, desktop_sm, desktop_state

DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_CAPTION_COLOR = 35
OBSIDIAN_COLOR_BGR = 0x000C0806  # BGR representation of #06080C
WINDOW_TITLE = "StepCOVNet"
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
    window_ref: list[typing.Any] = []

    try:
        if not prefer_browser:
            try:
                webview = _require_webview()
                prefs = state.prefs
                bridge = NativeBridge(
                    state,
                    window_getter=lambda: window_ref[0] if window_ref else None,
                    webview_mod=webview,
                )
                create_kwargs: dict[str, typing.Any] = {
                    "width": prefs.window_width,
                    "height": prefs.window_height,
                    "min_size": MIN_WINDOW_SIZE,
                    "background_color": WINDOW_BG_HEX,
                    "js_api": bridge,
                }
                if prefs.window_x is not None and prefs.window_y is not None:
                    create_kwargs["x"] = prefs.window_x
                    create_kwargs["y"] = prefs.window_y
                window = webview.create_window(
                    WINDOW_TITLE, server.url, **create_kwargs
                )
                window_ref.append(window)

                def _on_loaded() -> None:
                    hwnd = _try_extract_hwnd(window)
                    if hwnd:
                        apply_windows_dark_titlebar(hwnd)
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

                webview.start(debug=False)
                return 0
            except Exception as exc:  # noqa: BLE001
                if sys.stderr is not None:
                    print(
                        f"[stepcovnet-desktop] WebView unavailable ({exc}); "
                        f"opening browser at {server.url}",
                        file=sys.stderr,
                    )

        try:
            webbrowser.open(server.url)
            while not server.stop_event.wait(0.25):
                pass
        except KeyboardInterrupt:
            pass
        return 0
    finally:
        server.stop()


__all__ = [
    "DWMWA_CAPTION_COLOR",
    "DWMWA_USE_IMMERSIVE_DARK_MODE",
    "MIN_WINDOW_SIZE",
    "NativeBridge",
    "OBSIDIAN_COLOR_BGR",
    "WINDOW_BG_HEX",
    "WINDOW_TITLE",
    "apply_windows_dark_titlebar",
    "launch_desktop_studio",
]
