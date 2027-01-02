from __future__ import annotations

import ctypes
import os
import pathlib
import tempfile
import types
import unittest
from unittest import mock

from stepcovnet.desktop import state as desktop_state
from stepcovnet.desktop import window as desktop_window
from stepcovnet.desktop import window_win32
from stepcovnet.generator import presets
from tests.desktop import _window_test_helpers as _h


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
            fake_win = _h._FakeWindow(dialog_return=(str(audio),))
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

            legacy_win = _h._FakeWindow(dialog_return=(str(audio),))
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

            # Symlink extension spoofing, symlink loops, and NUL paths are rejected cleanly.
            spoof_link = tmp_p / "spoof.mp3"
            spoof_link.symlink_to(text_file)
            valid_link = tmp_p / "alias.mp3"
            valid_link.symlink_to(audio2)
            loop_a = tmp_p / "loop_a.wav"
            loop_b = tmp_p / "loop_b.wav"
            loop_a.symlink_to(loop_b)
            loop_b.symlink_to(loop_a)
            hardened_drop = bridge.register_dropped_paths(
                [str(spoof_link), str(loop_a), "bad\x00.wav", str(valid_link)]
            )
            self.assertEqual(hardened_drop["paths"], [str(audio2.resolve())])
            self.assertEqual(len(hardened_drop["media_ids"]), 1)
            self.assertEqual(
                state.media.resolve(hardened_drop["media_ids"][0]), audio2.resolve()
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
