import contextlib
import os
import pathlib
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

from stepcovnet.generator import desktop_api, desktop_state, desktop_window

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
            mock.patch.object(desktop_window.ctypes, "windll", None, create=True),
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
            mock.patch.object(
                desktop_window.ctypes, "windll", fake_windll, create=True
            ),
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
            mock.patch.object(
                desktop_window.ctypes, "windll", partial_windll, create=True
            ),
        ):
            self.assertFalse(desktop_window.apply_windows_dark_titlebar(12345))

        def _dwm_fail(*_a: object) -> int:
            raise OSError("dwm unavailable")

        err_windll = types.SimpleNamespace(
            dwmapi=types.SimpleNamespace(DwmSetWindowAttribute=_dwm_fail)
        )
        with (
            mock.patch.object(desktop_window.sys, "platform", "win32"),
            mock.patch.object(desktop_window.ctypes, "windll", err_windll, create=True),
        ):
            self.assertFalse(desktop_window.apply_windows_dark_titlebar(12345))

        with (
            mock.patch.object(desktop_window.sys, "platform", "win32"),
            mock.patch.object(
                desktop_window.ctypes,
                "windll",
                types.SimpleNamespace(),
                create=True,
            ),
        ):
            self.assertFalse(desktop_window.apply_windows_dark_titlebar(12345))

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
                for cb in fake_win.events.loaded.handlers:
                    cb()
                for cb in fake_win.events.closing.handlers:
                    cb()

            fake_wv.start.side_effect = _run_hooks
            with (
                _patched_webview_module(fake_wv),
                mock.patch.dict(
                    os.environ, {"STEPCOVNET_CACHE_DIR": str(tmp_p / "cache")}
                ),
            ):
                rc = desktop_window.launch_desktop_studio(
                    app_root=tmp_p, ui_dist_dir=dist
                )
            self.assertEqual(rc, 0)
            self.assertEqual(pre_window_pick, [""])
            self.assertEqual(post_window_pick, ["/music/picked.mp3"])
            fake_wv.create_window.assert_called_once()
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

            # Window with no events attribute at all, and window with empty events.
            win_no_events = types.SimpleNamespace()
            win_empty_events = types.SimpleNamespace(events=types.SimpleNamespace())

            windows = [win_int_hwnd, win_bad_hwnd, win_no_events, win_empty_events]
            for win in windows:
                fake_wv = mock.Mock(spec=["create_window", "start"])
                fake_wv.create_window.return_value = win

                def _run_hooks(*_a, _w: object = win, **_kw) -> None:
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


if __name__ == "__main__":
    unittest.main()
