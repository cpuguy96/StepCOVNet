from __future__ import annotations

import http.server
import io
import pathlib
import tempfile
import threading
import typing
import unittest
from unittest import mock

from stepcovnet.desktop import api_static
from stepcovnet.desktop import state as desktop_state


def _make_state(root: pathlib.Path) -> desktop_state.DesktopState:
    return desktop_state.DesktopState(
        app_root=root / "app",
        cache_dir=root / "cache",
        generator_mod=mock.Mock(spec=[]),
        beat_tracking_mod=mock.Mock(spec=[]),
        pretrained_mod=mock.Mock(spec=[]),
    )


class _StubServer:
    def __init__(
        self,
        *,
        ui_dist_dir: pathlib.Path,
        studio_state: desktop_state.DesktopState,
        auth_token: str = "test-token",
    ) -> None:
        self.ui_dist_dir = ui_dist_dir.resolve()
        self.studio_state = studio_state
        self.auth_token = auth_token
        self.static_cache_lock = threading.Lock()
        self.static_cache: dict[pathlib.Path, tuple[int, int, bytes, str]] = {}


class _BrokenWriter:
    def write(self, _data: bytes) -> int:
        raise BrokenPipeError("peer closed")


class _StubHandler:
    def __init__(
        self,
        server: _StubServer,
        *,
        headers: dict[str, str] | None = None,
        broken_pipe: bool = False,
    ) -> None:
        self.server = server
        self.headers = headers or {}
        self.status_code: int | None = None
        self.response_headers: dict[str, str] = {}
        self.headers_ended = False
        self.wfile: typing.Any = _BrokenWriter() if broken_pipe else io.BytesIO()

    def send_response(self, code: int) -> None:
        self.status_code = code

    def send_header(self, key: str, value: str) -> None:
        self.response_headers[key] = value

    def end_headers(self) -> None:
        self.headers_ended = True


class ApiStaticTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.dist = self.root / "dist"
        self.dist.mkdir()
        (self.dist / "index.html").write_text(
            "<!doctype html><html><head></head><body>ok</body></html>",
            encoding="utf-8",
        )
        self.state = _make_state(self.root)
        self.server = _StubServer(ui_dist_dir=self.dist, studio_state=self.state)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_serve_static_index_spa_errors_and_cache_invalidation(self) -> None:
        errors: list[tuple[int, dict[str, typing.Any]]] = []

        def send_json(status: int, payload: dict[str, typing.Any]) -> None:
            errors.append((status, payload))

        # Root path injects token and bootstrap with no-store Cache-Control.
        h_root = _StubHandler(self.server)
        api_static.serve_static(
            typing.cast(http.server.BaseHTTPRequestHandler, h_root),
            "/",
            send_json=send_json,
        )
        self.assertEqual(h_root.status_code, 200)
        self.assertEqual(h_root.response_headers["Cache-Control"], "no-store")
        body = h_root.wfile.getvalue().decode("utf-8")
        self.assertIn("window.__STEPCOVNET_TOKEN__", body)
        self.assertIn("window.__STEPCOVNET_BOOTSTRAP__", body)

        # NUL byte -> 400; traversal -> 403; missing extension -> 404.
        api_static.serve_static(
            typing.cast(http.server.BaseHTTPRequestHandler, _StubHandler(self.server)),
            "bad\x00.js",
            send_json=send_json,
        )
        api_static.serve_static(
            typing.cast(http.server.BaseHTTPRequestHandler, _StubHandler(self.server)),
            "../secret.txt",
            send_json=send_json,
        )
        api_static.serve_static(
            typing.cast(http.server.BaseHTTPRequestHandler, _StubHandler(self.server)),
            "missing.js",
            send_json=send_json,
        )
        self.assertEqual([code for code, _ in errors], [400, 403, 404])

        # SPA route without extension falls back to index.html.
        h_spa = _StubHandler(self.server)
        api_static.serve_static(
            typing.cast(http.server.BaseHTTPRequestHandler, h_spa),
            "/studio/queue",
            send_json=send_json,
        )
        self.assertEqual(h_spa.status_code, 200)

        # Assets under assets/ get immutable cache headers and populate server cache.
        assets_dir = self.dist / "assets"
        assets_dir.mkdir()
        js_file = assets_dir / "bundle.js"
        js_file.write_bytes(b"console.log(1);")
        h_js1 = _StubHandler(self.server)
        api_static.serve_static(
            typing.cast(http.server.BaseHTTPRequestHandler, h_js1),
            "/assets/bundle.js",
            send_json=send_json,
        )
        self.assertEqual(h_js1.status_code, 200)
        self.assertEqual(
            h_js1.response_headers["Cache-Control"],
            "public, max-age=31536000, immutable",
        )
        self.assertEqual(h_js1.wfile.getvalue(), b"console.log(1);")

        # Repeat request hits cache when mtime+size unchanged; size change invalidates.
        resolved_js = js_file.resolve()
        sig = self.server.static_cache[resolved_js][:2]
        self.server.static_cache[resolved_js] = (
            sig[0],
            sig[1],
            b"CACHED",
            "application/javascript; charset=utf-8",
        )
        h_js2 = _StubHandler(self.server)
        api_static.serve_static(
            typing.cast(http.server.BaseHTTPRequestHandler, h_js2),
            "/assets/bundle.js",
            send_json=send_json,
        )
        self.assertEqual(h_js2.wfile.getvalue(), b"CACHED")

        js_file.write_bytes(b"console.log(12345);")
        h_js3 = _StubHandler(self.server)
        api_static.serve_static(
            typing.cast(http.server.BaseHTTPRequestHandler, h_js3),
            "/assets/bundle.js",
            send_json=send_json,
        )
        self.assertEqual(h_js3.wfile.getvalue(), b"console.log(12345);")

        # Unknown file extension falls back to application/octet-stream without immutable header.
        blob_file = self.dist / "data.scbin"
        blob_file.write_bytes(b"\x00\x01")
        h_blob = _StubHandler(self.server)
        api_static.serve_static(
            typing.cast(http.server.BaseHTTPRequestHandler, h_blob),
            "/data.scbin",
            send_json=send_json,
        )
        self.assertEqual(h_blob.status_code, 200)
        self.assertEqual(
            h_blob.response_headers["Content-Type"], "application/octet-stream"
        )
        self.assertNotIn("Cache-Control", h_blob.response_headers)

        # Missing index.html yields 404 on SPA fallback.
        (self.dist / "index.html").unlink()
        errors.clear()
        api_static.serve_static(
            typing.cast(http.server.BaseHTTPRequestHandler, _StubHandler(self.server)),
            "/models",
            send_json=send_json,
        )
        self.assertEqual(errors[0][0], 404)

    def test_serve_media_full_range_unsatisfiable_and_broken_pipe(self) -> None:
        errors: list[tuple[int, dict[str, typing.Any]]] = []

        def send_json(status: int, payload: dict[str, typing.Any]) -> None:
            errors.append((status, payload))

        # Unknown media ID -> 404.
        api_static.serve_media(
            typing.cast(http.server.BaseHTTPRequestHandler, _StubHandler(self.server)),
            "nonexistent",
            send_json=send_json,
        )
        self.assertEqual(errors[0][0], 404)

        media_file = self.root / "clip.wav"
        media_file.write_bytes(b"0123456789ABCDEF")
        media_id = self.state.media.register(media_file)

        # Full 200 stream.
        h_full = _StubHandler(self.server)
        api_static.serve_media(
            typing.cast(http.server.BaseHTTPRequestHandler, h_full),
            media_id,
            send_json=send_json,
        )
        self.assertEqual(h_full.status_code, 200)
        self.assertEqual(h_full.response_headers["Accept-Ranges"], "bytes")
        self.assertEqual(h_full.wfile.getvalue(), b"0123456789ABCDEF")

        # Partial 206 Range stream.
        h_range = _StubHandler(self.server, headers={"Range": "bytes=4-7"})
        api_static.serve_media(
            typing.cast(http.server.BaseHTTPRequestHandler, h_range),
            media_id,
            send_json=send_json,
        )
        self.assertEqual(h_range.status_code, 206)
        self.assertEqual(h_range.response_headers["Content-Range"], "bytes 4-7/16")
        self.assertEqual(h_range.wfile.getvalue(), b"4567")

        # Unsatisfiable Range -> 416.
        h_416 = _StubHandler(self.server, headers={"Range": "bytes=50-60"})
        api_static.serve_media(
            typing.cast(http.server.BaseHTTPRequestHandler, h_416),
            media_id,
            send_json=send_json,
        )
        self.assertEqual(h_416.status_code, 416)
        self.assertEqual(h_416.response_headers["Content-Range"], "bytes */16")

        # BrokenPipeError during 200 and 206 streaming exits quietly.
        api_static.serve_media(
            typing.cast(
                http.server.BaseHTTPRequestHandler,
                _StubHandler(self.server, broken_pipe=True),
            ),
            media_id,
            send_json=send_json,
        )
        api_static.serve_media(
            typing.cast(
                http.server.BaseHTTPRequestHandler,
                _StubHandler(
                    self.server, headers={"Range": "bytes=0-3"}, broken_pipe=True
                ),
            ),
            media_id,
            send_json=send_json,
        )


if __name__ == "__main__":
    unittest.main()
