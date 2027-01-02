from __future__ import annotations

import pathlib
import tempfile
import typing
import unittest
from unittest import mock

from stepcovnet.desktop import api_routes_core, api_security
from stepcovnet.desktop import dialogs as desktop_dialogs
from stepcovnet.desktop import state as desktop_state


def _make_state(root: pathlib.Path) -> desktop_state.DesktopState:
    return desktop_state.DesktopState(
        app_root=root / "app",
        cache_dir=root / "cache",
        generator_mod=mock.Mock(spec=[]),
        beat_tracking_mod=mock.Mock(spec=[]),
        pretrained_mod=mock.Mock(spec=[]),
    )


class ApiRoutesCoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.state = _make_state(self.root)
        self.state.app_root.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_unmatched_routes_return_false(self) -> None:
        sent: list[tuple[int, dict[str, typing.Any]]] = []

        def send_json(code: int, payload: dict[str, typing.Any]) -> None:
            sent.append((code, payload))

        self.assertFalse(
            api_routes_core.handle_post_core(
                "/api/models/download", {}, self.state, send_json=send_json
            )
        )
        self.assertFalse(
            api_routes_core.handle_post_queue(
                "/api/queue/nonexistent", {}, self.state, send_json=send_json
            )
        )
        self.assertEqual(sent, [])

    def test_prefs_reveal_late_binding_and_dialog_allowlists(self) -> None:
        sent: list[tuple[int, dict[str, typing.Any]]] = []

        def send_json(code: int, payload: dict[str, typing.Any]) -> None:
            sent.append((code, payload))

        # /api/prefs updates state prefs cleanly
        self.assertTrue(
            api_routes_core.handle_post_core(
                "/api/prefs",
                {
                    "remember_output_folder": True,
                    "saved_output_dir": str(self.state.app_root),
                },
                self.state,
                send_json=send_json,
            )
        )
        self.assertEqual(sent[-1][0], 200)
        self.assertTrue(sent[-1][1]["remember_output_folder"])

        # /api/track/inspect rejects missing audio_path
        with self.assertRaises(ValueError):
            api_routes_core.handle_post_core(
                "/api/track/inspect", {}, self.state, send_json=send_json
            )

        # /api/system/reveal resolves api_security.reveal_in_file_manager at call time
        target = self.state.app_root / "song.sm"
        target.write_text("#TITLE:Demo;\n", encoding="utf-8")
        with mock.patch.object(
            api_security, "reveal_in_file_manager", return_value=True, autospec=True
        ) as m_reveal:
            self.assertTrue(
                api_routes_core.handle_post_core(
                    "/api/system/reveal",
                    {"path": str(target)},
                    self.state,
                    send_json=send_json,
                )
            )
            m_reveal.assert_called_once_with(str(target.resolve()))
            self.assertEqual(sent[-1], (200, {"ok": True}))

        # Explicit reveal_fn injection overrides the default
        seen: list[str | pathlib.Path] = []
        self.assertTrue(
            api_routes_core.handle_post_core(
                "/api/system/reveal",
                {"path": str(target)},
                self.state,
                send_json=send_json,
                reveal_fn=lambda p: (seen.append(p), False)[1],
            )
        )
        self.assertEqual(seen, [str(target.resolve())])
        self.assertEqual(sent[-1], (200, {"ok": False}))

        with self.assertRaises(ValueError):
            api_routes_core.handle_post_core(
                "/api/system/reveal", {"path": ""}, self.state, send_json=send_json
            )

        # Dialog routes sanitize untrusted kind/title/default_name
        with (
            mock.patch.object(
                desktop_dialogs, "pick_file", return_value="", autospec=True
            ) as m_pick_file,
            mock.patch.object(
                desktop_dialogs, "pick_folder", return_value="", autospec=True
            ) as m_pick_folder,
            mock.patch.object(
                desktop_dialogs, "save_zip", return_value="", autospec=True
            ) as m_save_zip,
        ):
            api_routes_core.handle_post_core(
                "/api/dialogs/pick-file",
                {"kind": "invalid", "title": "NotAllowed"},
                self.state,
                send_json=send_json,
            )
            m_pick_file.assert_called_once_with("audio", title=None)
            api_routes_core.handle_post_core(
                "/api/dialogs/pick-folder",
                {"title": "NotAllowed"},
                self.state,
                send_json=send_json,
            )
            m_pick_folder.assert_called_once_with(title="Select Output Folder")
            api_routes_core.handle_post_core(
                "/api/dialogs/save-zip",
                {"default_name": "../bad.zip"},
                self.state,
                send_json=send_json,
            )
            m_save_zip.assert_called_once_with(default_name="chart.zip")

    def test_handle_post_queue_add_start_validation_clear_and_cancel(self) -> None:
        sent: list[tuple[int, dict[str, typing.Any]]] = []

        def send_json(code: int, payload: dict[str, typing.Any]) -> None:
            sent.append((code, payload))

        # Starting a queue without an output folder raises ValueError
        with self.assertRaises(ValueError):
            api_routes_core.handle_post_queue(
                "/api/queue/start", {}, self.state, send_json=send_json
            )

        # Adding an audio file inside app_root registers a queue item
        audio = self.state.app_root / "track.mp3"
        audio.write_bytes(b"ID3")
        self.assertTrue(
            api_routes_core.handle_post_queue(
                "/api/queue/add",
                {"paths": ["", str(audio)]},
                self.state,
                send_json=send_json,
            )
        )
        self.assertEqual(sent[-1][0], 200)
        items = sent[-1][1]["items"]
        self.assertEqual(len(items), 1)

        # Removing and clearing queue items succeed
        self.assertTrue(
            api_routes_core.handle_post_queue(
                f"/api/queue/remove/{items[0]['id']}",
                {},
                self.state,
                send_json=send_json,
            )
        )
        self.assertEqual(sent[-1][0], 200)
        self.assertEqual(sent[-1][1]["items"], [])

        self.assertTrue(
            api_routes_core.handle_post_queue(
                "/api/queue/clear", {}, self.state, send_json=send_json
            )
        )
        self.assertEqual(sent[-1][0], 200)

        self.assertTrue(
            api_routes_core.handle_post_queue(
                "/api/queue/cancel", {}, self.state, send_json=send_json
            )
        )
        self.assertEqual(sent[-1][0], 200)


if __name__ == "__main__":
    unittest.main()
