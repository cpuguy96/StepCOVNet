import contextlib
import ctypes
import os
import pathlib
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

from stepcovnet.desktop import api as desktop_api
from stepcovnet.desktop import state as desktop_state
from stepcovnet.desktop import window as desktop_window
from stepcovnet.desktop import window_win32
from stepcovnet.generator import presets

_MISSING = object()


@contextlib.contextmanager
def _patched_webview_module(module: object):
    previous = sys.modules.get("webview", _MISSING)
    sys.modules["webview"] = module  # type: ignore[assignment]
    try:
        yield
    finally:
        if previous is _MISSING:
            sys.modules.pop("webview", None)
        else:
            sys.modules["webview"] = previous  # type: ignore[assignment]


class _FakeEvents:
    def __init__(self) -> None:
        self.loaded = _EventSlot()
        self.closing = _EventSlot()


class _EventSlot:
    def __init__(self) -> None:
        self.handlers: list = []

    def __iadd__(self, cb):
        self.handlers.append(cb)
        return self


class _FakeWindow:
    def __init__(self, dialog_return: object = None) -> None:
        self.dialog_return = dialog_return
        self.events = _FakeEvents()
        self.width: object = 1280
        self.height: object = 820
        self.x: object = 50
        self.y: object = 60
        self.evaluated: list[str] = []
        self.calls: list[tuple] = []
        self.raise_on_eval = False

    def create_file_dialog(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.dialog_return

    def evaluate_js(self, script: str) -> None:
        if self.raise_on_eval:
            raise RuntimeError("js eval failed")
        self.evaluated.append(script)


class _TwoTickEvent(threading.Event):
    def __init__(self) -> None:
        super().__init__()
        self.wait_calls = 0

    def wait(self, timeout: float | None = None) -> bool:
        self.wait_calls += 1
        return self.wait_calls >= 2


class NativeBridgeAndTitlebarTest(unittest.TestCase):
    def test_apply_windows_dark_titlebar_guards_and_dwmapi(self) -> None:
        with mock.patch.object(desktop_window.sys, "platform", "linux"):
            self.assertFalse(desktop_window.apply_windows_dark_titlebar(12345))
        with mock.patch.object(desktop_window.sys, "platform", "win32"):
            self.assertFalse(desktop_window.apply_windows_dark_titlebar(0))

        with (
            mock.patch.object(desktop_window.sys, "platform", "win32"),
            mock.patch.object(ctypes, "windll", None, create=True),
        ):
            self.assertFalse(desktop_window.apply_windows_dark_titlebar(12345))

        calls: list[tuple[int, int]] = []

        def _dwm_ok(hwnd: int, attr: int, _ptr: object, _size: int) -> int:
            calls.append((hwnd, attr))
            return 0

        fake_windll = types.SimpleNamespace(
            dwmapi=types.SimpleNamespace(DwmSetWindowAttribute=_dwm_ok)
        )
        with (
            mock.patch.object(desktop_window.sys, "platform", "win32"),
            mock.patch.object(ctypes, "windll", fake_windll, create=True),
        ):
            self.assertTrue(desktop_window.apply_windows_dark_titlebar(12345))
        self.assertEqual(
            calls,
            [
                (12345, desktop_window.DWMWA_USE_IMMERSIVE_DARK_MODE),
                (12345, desktop_window.DWMWA_CAPTION_COLOR),
            ],
        )

        partial_rcs = iter([0, 1])
        partial_windll = types.SimpleNamespace(
            dwmapi=types.SimpleNamespace(
                DwmSetWindowAttribute=lambda *_a: next(partial_rcs)
            )
        )
        with (
            mock.patch.object(desktop_window.sys, "platform", "win32"),
            mock.patch.object(ctypes, "windll", partial_windll, create=True),
        ):
            self.assertFalse(desktop_window.apply_windows_dark_titlebar(12345))

        def _dwm_fail(*_a: object) -> int:
            raise OSError("dwm unavailable")

        err_windll = types.SimpleNamespace(
            dwmapi=types.SimpleNamespace(DwmSetWindowAttribute=_dwm_fail)
        )
        with (
            mock.patch.object(desktop_window.sys, "platform", "win32"),
            mock.patch.object(ctypes, "windll", err_windll, create=True),
        ):
            self.assertFalse(desktop_window.apply_windows_dark_titlebar(12345))

        with (
            mock.patch.object(desktop_window.sys, "platform", "win32"),
            mock.patch.object(
                ctypes,
                "windll",
                types.SimpleNamespace(),
                create=True,
            ),
        ):
            self.assertFalse(desktop_window.apply_windows_dark_titlebar(12345))

    def test_resolve_window_icon_and_win32_app_id_and_wm_seticon(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "portable"
            res_dir = root / "resources"
            res_dir.mkdir(parents=True)
            ico = res_dir / "icon.ico"
            png = res_dir / "icon.png"
            ico.write_bytes(b"\x00\x00\x01\x00")
            png.write_bytes(b"\x89PNG\r\n\x1a\n")

            with (
                mock.patch.dict(
                    os.environ,
                    {presets.APP_ROOT_ENV_VAR: str(root)},
                    clear=False,
                ),
                mock.patch.object(desktop_window.sys, "platform", "win32"),
            ):
                self.assertEqual(
                    desktop_window.resolve_window_icon_path(None), ico.resolve()
                )
                self.assertEqual(
                    desktop_window.resolve_window_icon_path(root), ico.resolve()
                )
            with mock.patch.object(desktop_window.sys, "platform", "linux"):
                self.assertEqual(
                    desktop_window.resolve_window_icon_path(root), png.resolve()
                )
            # Duplicate root + env_root hits seen-dedup branch cleanly.
            empty_root = pathlib.Path(tmp) / "empty"
            empty_root.mkdir()
            with (
                mock.patch.dict(
                    os.environ,
                    {presets.APP_ROOT_ENV_VAR: str(empty_root)},
                    clear=True,
                ),
                mock.patch.object(
                    presets,
                    "repo_root",
                    return_value=empty_root,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_window.desktop_api,
                    "DEFAULT_UI_DIST_DIR",
                    empty_root / "no_dist",
                ),
            ):
                self.assertIsNone(desktop_window.resolve_window_icon_path(empty_root))

            # AppUserModelID guards + win32 call.
            with mock.patch.object(desktop_window.sys, "platform", "linux"):
                self.assertFalse(desktop_window.apply_windows_app_user_model_id())
            with (
                mock.patch.object(desktop_window.sys, "platform", "win32"),
                mock.patch.object(ctypes, "windll", None, create=True),
            ):
                self.assertFalse(desktop_window.apply_windows_app_user_model_id())
                self.assertFalse(desktop_window.apply_windows_app_user_model_id(" "))

            seen_ids: list[str] = []
            c_set_app_id = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_wchar_p)(
                lambda aid: seen_ids.append(aid) or 0
            )
            fake_shell = types.SimpleNamespace(
                shell32=types.SimpleNamespace(
                    SetCurrentProcessExplicitAppUserModelID=c_set_app_id
                )
            )
            with (
                mock.patch.object(desktop_window.sys, "platform", "win32"),
                mock.patch.object(ctypes, "windll", fake_shell, create=True),
            ):
                self.assertTrue(desktop_window.apply_windows_app_user_model_id())
            self.assertEqual(seen_ids, [desktop_window.WINDOWS_APP_USER_MODEL_ID])

            # WM_SETICON + DestroyIcon guards and happy path.
            with mock.patch.object(desktop_window.sys, "platform", "linux"):
                self.assertEqual(
                    desktop_window.apply_windows_window_icon(123, ico), (0, 0)
                )
                desktop_window.destroy_windows_icons([1, 2])
            with mock.patch.object(desktop_window.sys, "platform", "win32"):
                self.assertEqual(
                    desktop_window.apply_windows_window_icon(0, ico), (0, 0)
                )
                self.assertEqual(
                    desktop_window.apply_windows_window_icon(123, png), (0, 0)
                )
                with mock.patch.object(ctypes, "windll", None, create=True):
                    self.assertEqual(
                        desktop_window.apply_windows_window_icon(123, ico), (0, 0)
                    )
                    desktop_window.destroy_windows_icons([111])

            sent_msgs: list[tuple[int, int, int, int]] = []
            destroyed: list[int] = []
            loaded_sizes: list[tuple[int, int]] = []
            handles_iter = iter([1001, 1002, 0, 0])
            c_get_metric = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int)(
                lambda idx: (
                    48
                    if idx in (desktop_window.SM_CXICON, desktop_window.SM_CYICON)
                    else 16
                )
            )
            c_load_img = ctypes.CFUNCTYPE(
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_wchar_p,
                ctypes.c_uint,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint,
            )(
                lambda _hi, _p, _t, cx, cy, _f: (
                    loaded_sizes.append((cx, cy)) or next(handles_iter)
                )
            )
            c_send_msg = ctypes.CFUNCTYPE(
                ctypes.c_ssize_t,
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_size_t,
                ctypes.c_ssize_t,
            )(
                lambda hwnd, msg, wp, lp: (
                    sent_msgs.append((int(hwnd), int(msg), int(wp), int(lp))) or 0
                )
            )
            c_destroy_icon = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)(
                lambda h: destroyed.append(int(h)) or 1
            )
            fake_user32 = types.SimpleNamespace(
                user32=types.SimpleNamespace(
                    GetSystemMetrics=c_get_metric,
                    LoadImageW=c_load_img,
                    SendMessageW=c_send_msg,
                    DestroyIcon=c_destroy_icon,
                )
            )
            with (
                mock.patch.object(desktop_window.sys, "platform", "win32"),
                mock.patch.object(ctypes, "windll", fake_user32, create=True),
            ):
                handles = desktop_window.apply_windows_window_icon(999, ico)
                self.assertEqual(handles, (1001, 1002))
                # Zero handles skip SendMessageW cleanly.
                self.assertEqual(
                    desktop_window.apply_windows_window_icon(999, ico), (0, 0)
                )
                desktop_window.destroy_windows_icons([0, *handles])
            self.assertEqual(loaded_sizes[:2], [(48, 48), (16, 16)])
            self.assertEqual(
                sent_msgs,
                [
                    (999, desktop_window.WM_SETICON, desktop_window.ICON_BIG, 1001),
                    (999, desktop_window.WM_SETICON, desktop_window.ICON_SMALL, 1002),
                ],
            )
            self.assertEqual(destroyed, [1001, 1002])

            def _raise_os(*_a: object) -> int:
                raise OSError("fail")

            # Partial HICON cleanup when SendMessageW raises after LoadImageW succeeds.
            partial_destroyed: list[int] = []
            partial_handles = iter([2001, 2002])
            partial_windll = types.SimpleNamespace(
                user32=types.SimpleNamespace(
                    GetSystemMetrics=lambda _idx: 32,
                    LoadImageW=lambda *_a: next(partial_handles),
                    SendMessageW=_raise_os,
                    DestroyIcon=lambda h: partial_destroyed.append(h) or 1,
                )
            )
            with (
                mock.patch.object(desktop_window.sys, "platform", "win32"),
                mock.patch.object(ctypes, "windll", partial_windll, create=True),
            ):
                self.assertEqual(
                    desktop_window.apply_windows_window_icon(999, ico), (0, 0)
                )
            self.assertEqual(partial_destroyed, [2001, 2002])

            err_windll = types.SimpleNamespace(
                shell32=types.SimpleNamespace(
                    SetCurrentProcessExplicitAppUserModelID=_raise_os
                ),
                user32=types.SimpleNamespace(
                    GetSystemMetrics=_raise_os,
                    DestroyIcon=_raise_os,
                ),
            )
            with (
                mock.patch.object(desktop_window.sys, "platform", "win32"),
                mock.patch.object(ctypes, "windll", err_windll, create=True),
            ):
                self.assertFalse(desktop_window.apply_windows_app_user_model_id())
                self.assertEqual(
                    desktop_window.apply_windows_window_icon(999, ico), (0, 0)
                )
                desktop_window.destroy_windows_icons([1001])

    def test_native_bridge_dialogs_fallbacks_and_drop_registration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "a.wav"
            audio.write_bytes(b"wav")
            audio2 = tmp_p / "b.mp3"
            audio2.write_bytes(b"mp3")
            text_file = tmp_p / "notes.txt"
            text_file.write_text("not audio", encoding="utf-8")
            folder = tmp_p / "dir"
            folder.mkdir()
            state = desktop_state.DesktopState(
                app_root=tmp_p, cache_dir=tmp_p / "cache", token="t"
            )
            fake_win = _FakeWindow(dialog_return=(str(audio),))
            fake_wv = types.SimpleNamespace(
                FileDialog=types.SimpleNamespace(OPEN=10, FOLDER=20, SAVE=30)
            )
            bridge = desktop_window.NativeBridge(
                state, window_getter=lambda: fake_win, webview_mod=fake_wv
            )
            self.assertEqual(bridge.pick_audio_file(), str(audio))
            self.assertEqual(bridge.pick_audio_files(), [str(audio)])
            self.assertEqual(bridge.pick_folder("Out"), str(audio))
            self.assertEqual(bridge.pick_model_file(), str(audio))
            self.assertEqual(bridge.pick_image_file(), str(audio))
            self.assertEqual(bridge.save_zip_dialog("x.zip"), str(audio))

            fake_win.dialog_return = None
            self.assertEqual(bridge.pick_audio_file(), "")
            self.assertEqual(bridge.pick_audio_files(), [])

            fake_win.dialog_return = str(audio)
            self.assertEqual(bridge.pick_audio_file(), str(audio))

            fake_win.dialog_return = 12345
            self.assertEqual(bridge.pick_audio_file(), "")

            fake_win.dialog_return = [str(audio), "", str(audio2)]
            self.assertEqual(bridge.pick_audio_files(), [str(audio), str(audio2)])

            legacy_win = _FakeWindow(dialog_return=(str(audio),))
            legacy_bridge = desktop_window.NativeBridge(
                state,
                window_getter=lambda: legacy_win,
                webview_mod=types.SimpleNamespace(OPEN=77),
            )
            self.assertEqual(legacy_bridge.pick_audio_file(), str(audio))
            self.assertEqual(legacy_win.calls[-1][0][0], 77)

            partial_enum_bridge = desktop_window.NativeBridge(
                state,
                window_getter=lambda: legacy_win,
                webview_mod=types.SimpleNamespace(FileDialog=types.SimpleNamespace()),
            )
            self.assertEqual(partial_enum_bridge.pick_audio_file(), str(audio))
            self.assertEqual(legacy_win.calls[-1][0][0], 10)

            no_mod_bridge = desktop_window.NativeBridge(
                state, window_getter=lambda: legacy_win, webview_mod=None
            )
            self.assertEqual(no_mod_bridge.pick_audio_file(), str(audio))
            self.assertEqual(legacy_win.calls[-1][0][0], 10)

            dropped = bridge.register_dropped_paths(
                [str(audio), str(text_file), str(folder), "", str(tmp_p / "missing")]
            )
            self.assertEqual(
                dropped["paths"], [str(audio.resolve()), str(folder.resolve())]
            )
            self.assertEqual(len(dropped["media_ids"]), 1)
            self.assertEqual(
                bridge.register_dropped_paths([]), {"paths": [], "media_ids": []}
            )

            with mock.patch.object(
                desktop_window.desktop_api,
                "reveal_in_file_manager",
                side_effect=[True, False],
                autospec=True,
            ):
                self.assertEqual(bridge.reveal_path(str(audio)), {"ok": True})
                self.assertEqual(
                    bridge.reveal_path(str(audio)),
                    {"ok": False, "error": "Path could not be opened."},
                )
            self.assertFalse(bridge.reveal_path("")["ok"])

            for no_win in (
                desktop_window.NativeBridge(state, window_getter=lambda: None),
                desktop_window.NativeBridge(state),
            ):
                self.assertEqual(no_win.pick_audio_file(), "")
                self.assertEqual(no_win.pick_audio_files(), [])
                self.assertEqual(no_win.pick_folder(), "")
                self.assertEqual(no_win.pick_model_file(), "")
                self.assertEqual(no_win.pick_image_file(), "")
                self.assertEqual(no_win.save_zip_dialog(), "")


class LaunchDesktopStudioTest(unittest.TestCase):
    def test_launch_with_fake_webview_hooks_events_and_saves_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            dist = tmp_p / "dist"
            dist.mkdir()
            (dist / "index.html").write_text(
                "<html><head></head></html>", encoding="utf-8"
            )

            fake_win = _FakeWindow(dialog_return=("/music/picked.mp3",))
            fake_win.destroyed = False
            fake_win.destroy = lambda: setattr(fake_win, "destroyed", True)
            fake_win.native = types.SimpleNamespace(Handle=777)
            res_ico = tmp_p / "resources" / "icon.ico"
            res_ico.parent.mkdir(parents=True)
            res_ico.write_bytes(b"\x00\x00\x01\x00")
            fake_wv = mock.Mock(spec=["create_window", "start", "FileDialog"])
            fake_wv.FileDialog = types.SimpleNamespace(OPEN=10, FOLDER=20, SAVE=30)
            captured_bridge: list[desktop_window.NativeBridge] = []
            pre_window_pick: list[str] = []

            def _create_window(*_a, **kw):
                bridge = kw["js_api"]
                captured_bridge.append(bridge)
                pre_window_pick.append(bridge.pick_audio_file())
                return fake_win

            fake_wv.create_window.side_effect = _create_window
            post_window_pick: list[str] = []

            def _run_hooks(*_a, **_kw) -> None:
                post_window_pick.append(captured_bridge[0].pick_audio_file())
                # Trigger loaded 3x: initial icons, replaced icons, then (0, 0) no-op.
                for cb in fake_win.events.loaded.handlers:
                    cb()
                for cb in fake_win.events.loaded.handlers:
                    cb()
                for cb in fake_win.events.loaded.handlers:
                    cb()
                for cb in fake_win.events.closing.handlers:
                    cb()
                # Exercise registered close-window callback while window is live.
                close_cb = captured_bridge[0]._state.close_window_callback
                self.assertIsNotNone(close_cb)
                assert close_cb is not None
                close_cb()

            fake_wv.start.side_effect = _run_hooks
            with (
                _patched_webview_module(fake_wv),
                mock.patch.dict(
                    os.environ, {"STEPCOVNET_CACHE_DIR": str(tmp_p / "cache")}
                ),
                mock.patch.object(
                    desktop_window,
                    "apply_windows_window_icon",
                    side_effect=[(501, 502), (601, 602), (0, 0)],
                    autospec=True,
                ) as m_icon,
                mock.patch.object(
                    desktop_window,
                    "destroy_windows_icons",
                    autospec=True,
                ) as m_destroy_icons,
            ):
                rc = desktop_window.launch_desktop_studio(
                    app_root=tmp_p, ui_dist_dir=dist
                )
            self.assertEqual(rc, 0)
            self.assertTrue(fake_win.destroyed)
            self.assertIsNone(captured_bridge[0]._state.close_window_callback)
            self.assertEqual(pre_window_pick, [""])
            self.assertEqual(post_window_pick, ["/music/picked.mp3"])
            fake_wv.create_window.assert_called_once()
            self.assertIn("icon", fake_wv.start.call_args.kwargs)
            self.assertEqual(m_icon.call_count, 3)
            self.assertEqual(
                m_destroy_icons.call_args_list,
                [mock.call([501, 502]), mock.call([601, 602])],
            )
            self.assertTrue(fake_win.evaluated)
            reloaded = desktop_state.load_prefs(tmp_p / "cache")
            self.assertEqual(reloaded.window_width, 1280)
            self.assertEqual(reloaded.window_height, 820)

    def test_launch_restores_position_applies_hwnd_and_native_drop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            cache = tmp_p / "cache"
            dist = tmp_p / "dist"
            dist.mkdir()
            (dist / "index.html").write_text(
                "<html><head></head></html>", encoding="utf-8"
            )
            audio = tmp_p / "drop.wav"
            audio.write_bytes(b"wav")
            desktop_state.save_prefs(
                desktop_state.DesktopPrefs(window_x=110, window_y=220),
                cache_dir=cache,
            )

            drop_slot = _EventSlot()
            fake_win = _FakeWindow()
            fake_win.native = types.SimpleNamespace(
                Handle=types.SimpleNamespace(ToInt64=lambda: 98765)
            )
            fake_win.dom = types.SimpleNamespace(
                document=types.SimpleNamespace(
                    events=types.SimpleNamespace(drop=drop_slot)
                )
            )
            fake_wv = mock.Mock(spec=["create_window", "start", "FileDialog"])
            fake_wv.FileDialog = types.SimpleNamespace(OPEN=10, FOLDER=20, SAVE=30)
            fake_wv.create_window.return_value = fake_win

            def _run_hooks(*_a, **_kw) -> None:
                for cb in fake_win.events.loaded.handlers:
                    cb()
                self.assertEqual(fake_win.evaluated, [])
                self.assertEqual(len(drop_slot.handlers), 1)
                handler = drop_slot.handlers[0]
                handler("not-a-dict")
                handler({"dataTransfer": "invalid"})
                handler({"dataTransfer": {"files": [{"pywebviewFullPath": ""}]}})
                self.assertEqual(fake_win.evaluated, [])
                handler(
                    {
                        "dataTransfer": {
                            "files": [
                                {"pywebviewFullPath": str(audio)},
                                {"pywebviewFullPath": ""},
                                "ignored",
                            ]
                        }
                    }
                )
                fake_win.raise_on_eval = True
                handler(
                    {"dataTransfer": {"files": [{"pywebviewFullPath": str(audio)}]}}
                )

            fake_wv.start.side_effect = _run_hooks
            with (
                _patched_webview_module(fake_wv),
                mock.patch.dict(os.environ, {"STEPCOVNET_CACHE_DIR": str(cache)}),
                mock.patch.object(
                    desktop_window,
                    "apply_windows_dark_titlebar",
                    return_value=True,
                    autospec=True,
                ) as m_dark,
            ):
                rc = desktop_window.launch_desktop_studio(
                    app_root=tmp_p, ui_dist_dir=dist
                )
            self.assertEqual(rc, 0)
            _, kw = fake_wv.create_window.call_args
            self.assertEqual(kw["x"], 110)
            self.assertEqual(kw["y"], 220)
            m_dark.assert_called_once_with(98765)
            self.assertEqual(len(fake_win.evaluated), 1)
            self.assertIn("stepcovnet:files-dropped", fake_win.evaluated[0])

    def test_launch_hwnd_variants_empty_geometry_and_missing_events(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            dist = tmp_p / "dist"
            dist.mkdir()
            (dist / "index.html").write_text(
                "<html><head></head></html>", encoding="utf-8"
            )
            cache = tmp_p / "cache"

            # Plain int Handle + non-int/bool geometry on closing (patch stays empty).
            win_int_hwnd = _FakeWindow()
            win_int_hwnd.native = types.SimpleNamespace(Handle=4321)
            win_int_hwnd.width = True
            win_int_hwnd.height = None
            win_int_hwnd.x = "bad"
            win_int_hwnd.y = False

            # Unparseable Handle -> _try_extract_hwnd returns 0.
            win_bad_hwnd = _FakeWindow()
            win_bad_hwnd.native = types.SimpleNamespace(Handle="not-an-int")

            # Missing native/Handle + no destroy() method -> covers handle=None and close no-op.
            win_no_native = _FakeWindow()

            # Window with no events attribute at all, and window with empty events.
            win_no_events = types.SimpleNamespace()
            win_empty_events = types.SimpleNamespace(events=types.SimpleNamespace())

            windows = [
                win_int_hwnd,
                win_bad_hwnd,
                win_no_native,
                win_no_events,
                win_empty_events,
            ]
            for win in windows:
                fake_wv = mock.Mock(spec=["create_window", "start"])
                captured_st: list[desktop_state.DesktopState] = []

                def _cap_win(
                    *_a,
                    _w: object = win,
                    _st: list[desktop_state.DesktopState] = captured_st,
                    **kw: object,
                ) -> object:
                    _st.append(kw["js_api"]._state)
                    return _w

                fake_wv.create_window.side_effect = _cap_win

                def _run_hooks(
                    *_a,
                    _w: object = win,
                    _st: list[desktop_state.DesktopState] = captured_st,
                    **_kw,
                ) -> None:
                    if _st and _st[0].close_window_callback is not None:
                        _st[0].close_window_callback()
                    ev = getattr(_w, "events", None)
                    for slot_name in ("loaded", "closing"):
                        slot = getattr(ev, slot_name, None)
                        if slot is not None:
                            for cb in slot.handlers:
                                cb()

                fake_wv.start.side_effect = _run_hooks
                with (
                    _patched_webview_module(fake_wv),
                    mock.patch.dict(os.environ, {"STEPCOVNET_CACHE_DIR": str(cache)}),
                    mock.patch.object(
                        desktop_window,
                        "resolve_window_icon_path",
                        return_value=None,
                        autospec=True,
                    ),
                    mock.patch.object(
                        desktop_window,
                        "apply_windows_dark_titlebar",
                        return_value=False,
                        autospec=True,
                    ) as m_dark,
                ):
                    rc = desktop_window.launch_desktop_studio(
                        app_root=tmp_p, ui_dist_dir=dist
                    )
                self.assertEqual(rc, 0)
                if win is win_int_hwnd:
                    m_dark.assert_called_once_with(4321)
                    self.assertNotIn("icon", fake_wv.start.call_args.kwargs)
                else:
                    m_dark.assert_not_called()

    def test_launch_falls_back_to_browser_when_webview_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            dist = tmp_p / "dist"
            dist.mkdir()
            (dist / "index.html").write_text(
                "<html><head></head></html>", encoding="utf-8"
            )

            def _stop_after_open(_url: str) -> bool:
                raise KeyboardInterrupt

            with (
                _patched_webview_module(None),
                mock.patch.object(
                    desktop_window.webbrowser,
                    "open",
                    side_effect=_stop_after_open,
                    autospec=True,
                ) as m_open,
                mock.patch.dict(
                    os.environ, {"STEPCOVNET_CACHE_DIR": str(tmp_p / "cache")}
                ),
            ):
                rc = desktop_window.launch_desktop_studio(
                    app_root=tmp_p, ui_dist_dir=dist
                )
            self.assertEqual(rc, 0)
            m_open.assert_called_once()

            with (
                _patched_webview_module(None),
                mock.patch.object(desktop_window.sys, "stderr", None),
                mock.patch.object(
                    desktop_window.webbrowser,
                    "open",
                    side_effect=_stop_after_open,
                    autospec=True,
                ) as m_open_silent,
                mock.patch.dict(
                    os.environ, {"STEPCOVNET_CACHE_DIR": str(tmp_p / "cache")}
                ),
            ):
                rc_silent = desktop_window.launch_desktop_studio(
                    app_root=tmp_p, ui_dist_dir=dist
                )
            self.assertEqual(rc_silent, 0)
            m_open_silent.assert_called_once()

    def test_launch_prefer_browser_loops_until_stop_event(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            dist = tmp_p / "dist"
            dist.mkdir()
            (dist / "index.html").write_text(
                "<html><head></head></html>", encoding="utf-8"
            )
            tick_event = _TwoTickEvent()
            real_server_cls = desktop_api.DesktopApiServer

            def _make_server(*args, **kwargs):
                srv = real_server_cls(*args, **kwargs)
                srv.stop_event = tick_event
                return srv

            with (
                mock.patch.object(
                    desktop_window.desktop_api,
                    "DesktopApiServer",
                    side_effect=_make_server,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_window.webbrowser,
                    "open",
                    return_value=True,
                    autospec=True,
                ) as m_open,
                mock.patch.dict(
                    os.environ, {"STEPCOVNET_CACHE_DIR": str(tmp_p / "cache")}
                ),
            ):
                rc = desktop_window.launch_desktop_studio(
                    app_root=tmp_p, ui_dist_dir=dist, prefer_browser=True
                )
            self.assertEqual(rc, 0)
            self.assertEqual(tick_event.wait_calls, 2)
            m_open.assert_called_once()

    def test_webview_start_failure_clears_close_cb_and_falls_back_to_browser(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            dist = tmp_p / "dist"
            dist.mkdir()
            (dist / "index.html").write_text(
                "<html><head></head></html>", encoding="utf-8"
            )
            fake_win = _FakeWindow()
            fake_wv = mock.Mock(spec=["create_window", "start"])
            captured_state: list[desktop_state.DesktopState] = []

            def _create_window(*_a, **kw):
                captured_state.append(kw["js_api"]._state)
                return fake_win

            fake_wv.create_window.side_effect = _create_window
            fake_wv.start.side_effect = RuntimeError("webview init failed")

            observed_browser_cb: list[object] = []

            def _open_and_stop(_url: str) -> bool:
                cb = captured_state[0].close_window_callback
                observed_browser_cb.append(cb)
                assert cb is not None
                cb()
                return True

            with (
                _patched_webview_module(fake_wv),
                mock.patch.object(
                    desktop_window.webbrowser,
                    "open",
                    side_effect=_open_and_stop,
                    autospec=True,
                ),
                mock.patch.dict(
                    os.environ, {"STEPCOVNET_CACHE_DIR": str(tmp_p / "cache")}
                ),
            ):
                rc = desktop_window.launch_desktop_studio(
                    app_root=tmp_p, ui_dist_dir=dist
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(observed_browser_cb), 1)
            self.assertIsNotNone(observed_browser_cb[0])
            self.assertIsNone(captured_state[0].close_window_callback)

    def test_compute_initial_window_bounds_and_linux_screen_clamping(self) -> None:
        self.assertEqual(
            desktop_window.compute_initial_window_bounds(1240, 800),
            (1240, 800, desktop_window.MIN_WINDOW_SIZE),
        )
        # Compact 800x600 Xvfb display clamps both initial size and min_size.
        self.assertEqual(
            desktop_window.compute_initial_window_bounds(
                1240, 800, screen_size=(800, 600)
            ),
            (796, 570, (796, 570)),
        )
        # Invalid/zero screen size leaves defaults intact.
        self.assertEqual(
            desktop_window.compute_initial_window_bounds(1240, 800, screen_size=(0, 0)),
            (1240, 800, desktop_window.MIN_WINDOW_SIZE),
        )

        # Primary screen detection on Linux (valid, empty, bad types, raising, non-Linux).
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            dist = tmp_p / "dist"
            dist.mkdir()
            (dist / "index.html").write_text(
                "<html><head></head></html>", encoding="utf-8"
            )
            fake_win = _FakeWindow()
            fake_wv = mock.Mock(spec=["create_window", "start", "screens"])
            fake_wv.screens = [types.SimpleNamespace(width=800, height=600)]
            fake_wv.create_window.return_value = fake_win
            fake_wv.start.return_value = None
            with (
                _patched_webview_module(fake_wv),
                mock.patch.object(desktop_window.sys, "platform", "linux"),
                mock.patch.dict(
                    os.environ, {"STEPCOVNET_CACHE_DIR": str(tmp_p / "cache")}
                ),
            ):
                rc = desktop_window.launch_desktop_studio(
                    app_root=tmp_p, ui_dist_dir=dist
                )
            self.assertEqual(rc, 0)
            _, kw = fake_wv.create_window.call_args
            self.assertEqual(kw["width"], 796)
            self.assertEqual(kw["height"], 570)
            self.assertEqual(kw["min_size"], (796, 570))

            # Non-Linux, empty screens, bool dims, and raising screens fall back cleanly.
            with mock.patch.object(desktop_window.sys, "platform", "win32"):
                self.assertIsNone(desktop_window._detect_primary_screen_size(fake_wv))
            with mock.patch.object(desktop_window.sys, "platform", "linux"):
                self.assertIsNone(
                    desktop_window._detect_primary_screen_size(
                        types.SimpleNamespace(screens=[])
                    )
                )
                self.assertIsNone(
                    desktop_window._detect_primary_screen_size(
                        types.SimpleNamespace(
                            screens=[types.SimpleNamespace(width=True, height=600)]
                        )
                    )
                )

                class _RaisingScreens:
                    @property
                    def screens(self) -> object:
                        raise RuntimeError("no display")

                self.assertIsNone(
                    desktop_window._detect_primary_screen_size(_RaisingScreens())
                )

    def test_launch_preset_refresh_thread_respects_auto_update_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            dist = tmp_p / "dist"
            dist.mkdir()
            (dist / "index.html").write_text("<html></html>", encoding="utf-8")
            fake_wv = mock.Mock(spec=["create_window", "start"])
            fake_wv.create_window.return_value = _FakeWindow()
            with (
                _patched_webview_module(fake_wv),
                mock.patch.dict(
                    os.environ, {"STEPCOVNET_AUTO_UPDATE_PRESETS": "0"}, clear=False
                ),
                mock.patch.object(
                    desktop_window.desktop_launch,
                    "refresh_remote_presets",
                    autospec=True,
                ) as m_refresh,
            ):
                rc = desktop_window.launch_desktop_studio(
                    app_root=tmp_p, ui_dist_dir=dist
                )
            self.assertEqual(rc, 0)
            m_refresh.assert_not_called()

            called = desktop_window.threading.Event()

            def _record_refresh(_app_root: pathlib.Path) -> None:
                called.set()

            with (
                _patched_webview_module(fake_wv),
                mock.patch.dict(
                    os.environ, {"STEPCOVNET_AUTO_UPDATE_PRESETS": "1"}, clear=False
                ),
                mock.patch.object(
                    desktop_window.desktop_launch,
                    "refresh_remote_presets",
                    side_effect=_record_refresh,
                    autospec=True,
                ) as m_refresh_on,
            ):
                rc_on = desktop_window.launch_desktop_studio(
                    app_root=tmp_p, ui_dist_dir=dist
                )
            self.assertEqual(rc_on, 0)
            self.assertTrue(called.wait(timeout=5.0))
            m_refresh_on.assert_called_once()

    def test_nightly_channel_sets_window_title_aumid_and_bootstrap_payload(
        self,
    ) -> None:
        self.assertEqual(
            desktop_window.resolve_window_title("nightly"), "StepCOVNet Nightly"
        )
        self.assertEqual(desktop_window.resolve_window_title("stable"), "StepCOVNet")
        self.assertEqual(
            desktop_window.resolve_windows_app_user_model_id("nightly"),
            "net.stepcov.desktop.nightly",
        )
        self.assertEqual(
            desktop_window.resolve_windows_app_user_model_id("stable"),
            "net.stepcov.desktop",
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            (tmp_p / "app").mkdir(parents=True)
            (tmp_p / "app" / "bundle_manifest.json").write_text(
                '{"version":"2.2.1","release_channel":"nightly"}',
                encoding="utf-8",
            )
            dist = tmp_p / "dist"
            dist.mkdir()
            (dist / "index.html").write_text("<html></html>", encoding="utf-8")

            state = desktop_window.desktop_state.DesktopState(app_root=tmp_p)
            boot = state.bootstrap_payload(token="t1")
            self.assertEqual(boot["release_channel"], "nightly")

            fake_wv = mock.Mock(spec=["create_window", "start"])
            fake_wv.create_window.return_value = _FakeWindow()
            with (
                _patched_webview_module(fake_wv),
                mock.patch.dict(
                    os.environ,
                    {
                        "STEPCOVNET_AUTO_UPDATE_PRESETS": "0",
                        "STEPCOVNET_RELEASE_CHANNEL": "",
                        "STEPCOVNET_BUNDLE_ROOT": "",
                    },
                    clear=False,
                ),
                mock.patch.object(
                    desktop_window,
                    "apply_windows_app_user_model_id",
                    autospec=True,
                ) as m_aumid,
            ):
                rc = desktop_window.launch_desktop_studio(
                    app_root=tmp_p, ui_dist_dir=dist
                )
            self.assertEqual(rc, 0)
            m_aumid.assert_called_once_with("net.stepcov.desktop.nightly")
            self.assertEqual(
                fake_wv.create_window.call_args.args[0], "StepCOVNet Nightly"
            )

    def test_window_win32_submodule_facade_parity(self) -> None:
        self.assertIs(
            desktop_window.resolve_window_icon_path,
            window_win32.resolve_window_icon_path,
        )
        self.assertIs(
            desktop_window.resolve_window_title, window_win32.resolve_window_title
        )
        self.assertIs(
            desktop_window.resolve_windows_app_user_model_id,
            window_win32.resolve_windows_app_user_model_id,
        )
        self.assertIs(
            desktop_window.apply_windows_app_user_model_id,
            window_win32.apply_windows_app_user_model_id,
        )
        self.assertIs(
            desktop_window.apply_windows_window_icon,
            window_win32.apply_windows_window_icon,
        )
        self.assertIs(
            desktop_window.destroy_windows_icons, window_win32.destroy_windows_icons
        )
        self.assertIs(
            desktop_window.apply_windows_dark_titlebar,
            window_win32.apply_windows_dark_titlebar,
        )
        for const_name in (
            "DWMWA_USE_IMMERSIVE_DARK_MODE",
            "DWMWA_CAPTION_COLOR",
            "OBSIDIAN_COLOR_BGR",
            "WINDOWS_APP_USER_MODEL_ID",
            "WINDOWS_NIGHTLY_APP_USER_MODEL_ID",
            "WM_SETICON",
            "ICON_SMALL",
            "ICON_BIG",
            "IMAGE_ICON",
            "LR_LOADFROMFILE",
            "SM_CXICON",
            "SM_CYICON",
            "SM_CXSMICON",
            "SM_CYSMICON",
            "WINDOW_TITLE",
            "NIGHTLY_WINDOW_TITLE",
        ):
            self.assertEqual(
                getattr(desktop_window, const_name),
                getattr(window_win32, const_name),
            )


if __name__ == "__main__":
    unittest.main()
