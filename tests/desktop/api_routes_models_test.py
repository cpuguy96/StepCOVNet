from __future__ import annotations

import pathlib
import tempfile
import typing
import unittest
from unittest import mock

from stepcovnet.desktop import api_routes_models
from stepcovnet.desktop import state as desktop_state


def _make_state(root: pathlib.Path) -> desktop_state.DesktopState:
    return desktop_state.DesktopState(
        app_root=root / "app",
        cache_dir=root / "cache",
        generator_mod=mock.Mock(spec=[]),
        beat_tracking_mod=mock.Mock(spec=[]),
        pretrained_mod=mock.Mock(spec=[]),
    )


class ApiRoutesModelsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.state = _make_state(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_unmatched_route_returns_false(self) -> None:
        sent: list[tuple[int, dict[str, typing.Any]]] = []

        def send_json(code: int, payload: dict[str, typing.Any]) -> None:
            sent.append((code, payload))

        self.assertFalse(
            api_routes_models.handle_post_models(
                "/api/prefs", {}, self.state, send_json=send_json
            )
        )
        self.assertEqual(sent, [])

    def test_download_validation_conflict_and_lock_release(self) -> None:
        sent: list[tuple[int, dict[str, typing.Any]]] = []

        def send_json(code: int, payload: dict[str, typing.Any]) -> None:
            sent.append((code, payload))

        # Invalid preset raises ValueError before acquiring any locks.
        with self.assertRaises(ValueError):
            api_routes_models.handle_post_models(
                "/api/models/download",
                {"preset": "not_a_real_preset"},
                self.state,
                send_json=send_json,
            )

        # Busy model_op returns 409 without disturbing existing holder.
        held_op = self.state.try_acquire_model_op("download")
        assert held_op is not None
        try:
            self.assertTrue(
                api_routes_models.handle_post_models(
                    "/api/models/download",
                    {"preset": "fast"},
                    self.state,
                    send_json=send_json,
                )
            )
            self.assertEqual(sent[-1][0], 409)
        finally:
            self.state.release_model_op(held_op)

        # Busy exec_lock returns 409 AND releases model_op so later ops succeed.
        self.assertTrue(self.state.try_acquire_exec_lock())
        try:
            self.assertTrue(
                api_routes_models.handle_post_models(
                    "/api/models/download",
                    {"preset": "fast"},
                    self.state,
                    send_json=send_json,
                )
            )
            self.assertEqual(sent[-1][0], 409)
            probe_op = self.state.try_acquire_model_op("probe")
            self.assertIsNotNone(probe_op)
            if probe_op is not None:
                self.state.release_model_op(probe_op)
        finally:
            self.state.release_exec_lock()

    def test_remove_unload_and_cache_clear_routes(self) -> None:
        sent: list[tuple[int, dict[str, typing.Any]]] = []

        def send_json(code: int, payload: dict[str, typing.Any]) -> None:
            sent.append((code, payload))

        with self.assertRaises(ValueError):
            api_routes_models.handle_post_models(
                "/api/models/remove",
                {"preset": "bad_preset"},
                self.state,
                send_json=send_json,
            )

        held_op = self.state.try_acquire_model_op("remove")
        assert held_op is not None
        try:
            self.assertTrue(
                api_routes_models.handle_post_models(
                    "/api/models/remove",
                    {"preset": "fast"},
                    self.state,
                    send_json=send_json,
                )
            )
            self.assertEqual(sent[-1][0], 409)
        finally:
            self.state.release_model_op(held_op)

        # Busy exec_lock returns 409 AND releases model_op.
        self.assertTrue(self.state.try_acquire_exec_lock())
        try:
            self.assertTrue(
                api_routes_models.handle_post_models(
                    "/api/models/remove",
                    {"preset": "fast"},
                    self.state,
                    send_json=send_json,
                )
            )
            self.assertEqual(sent[-1][0], 409)
            probe_op = self.state.try_acquire_model_op("probe")
            self.assertIsNotNone(probe_op)
            if probe_op is not None:
                self.state.release_model_op(probe_op)
        finally:
            self.state.release_exec_lock()

        # /api/models/unload and /api/models/cache/clear succeed with 200
        self.assertTrue(
            api_routes_models.handle_post_models(
                "/api/models/unload", {}, self.state, send_json=send_json
            )
        )
        self.assertEqual(sent[-1][0], 200)
        self.assertTrue(sent[-1][1]["ok"])

        self.assertTrue(
            api_routes_models.handle_post_models(
                "/api/models/cache/clear", {}, self.state, send_json=send_json
            )
        )
        self.assertEqual(sent[-1][0], 200)
        self.assertTrue(sent[-1][1]["ok"])


if __name__ == "__main__":
    unittest.main()
