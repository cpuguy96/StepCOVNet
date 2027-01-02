from __future__ import annotations

import os
import pathlib
import tempfile
import types
import unittest
from typing import Any
from unittest import mock

from stepcovnet.desktop import api as desktop_api
from stepcovnet.desktop import state as desktop_state
from stepcovnet.desktop import window as desktop_window
from tests.desktop import _window_test_helpers as _h


class LaunchDesktopStudioTest(unittest.TestCase):
    def test_launch_with_fake_webview_hooks_events_and_saves_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            dist = tmp_p / "dist"
            dist.mkdir()
            (dist / "index.html").write_text(
                "<html><head></head></html>", encoding="utf-8"
            )

            fake_win = _h._FakeWindow(dialog_return=("/music/picked.mp3",))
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
                _h._patched_webview_module(fake_wv),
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

            drop_slot = _h._EventSlot()
            fake_win = _h._FakeWindow()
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
                _h._patched_webview_module(fake_wv),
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
            win_int_hwnd = _h._FakeWindow()
            win_int_hwnd.native = types.SimpleNamespace(Handle=4321)
            win_int_hwnd.width = True
            win_int_hwnd.height = None
            win_int_hwnd.x = "bad"
            win_int_hwnd.y = False

            # Unparseable Handle -> _try_extract_hwnd returns 0.
            win_bad_hwnd = _h._FakeWindow()
            win_bad_hwnd.native = types.SimpleNamespace(Handle="not-an-int")

            # Missing native/Handle + no destroy() -> handle=None and close no-op.
            win_no_native = _h._FakeWindow()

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
                    **kw: Any,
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
                    _h._patched_webview_module(fake_wv),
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
                _h._patched_webview_module(None),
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
                _h._patched_webview_module(None),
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
            tick_event = _h._TwoTickEvent()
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
            fake_win = _h._FakeWindow()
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
                _h._patched_webview_module(fake_wv),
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

        # Primary screen detection on Linux (valid, empty, bad, raising, non-Linux).
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            dist = tmp_p / "dist"
            dist.mkdir()
            (dist / "index.html").write_text(
                "<html><head></head></html>", encoding="utf-8"
            )
            fake_win = _h._FakeWindow()
            fake_wv = mock.Mock(spec=["create_window", "start", "screens"])
            fake_wv.screens = [types.SimpleNamespace(width=800, height=600)]
            fake_wv.create_window.return_value = fake_win
            fake_wv.start.return_value = None
            with (
                _h._patched_webview_module(fake_wv),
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

            # Non-Linux, empty, bool dims, and raising screens fall back cleanly.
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
            fake_wv.create_window.return_value = _h._FakeWindow()
            with (
                _h._patched_webview_module(fake_wv),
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
                _h._patched_webview_module(fake_wv),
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
            fake_wv.create_window.return_value = _h._FakeWindow()
            with (
                _h._patched_webview_module(fake_wv),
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


if __name__ == "__main__":
    unittest.main()
