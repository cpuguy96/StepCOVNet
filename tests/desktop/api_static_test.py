from __future__ import annotations

import errno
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

    def test_serve_static_symlinked_dist_and_toctou_oserror_return_404(self) -> None:
        errors: list[tuple[int, dict[str, typing.Any]]] = []

        def send_json(status: int, payload: dict[str, typing.Any]) -> None:
            errors.append((status, payload))

        # Symlinked ui_dist_dir (unresolved) resolves cleanly instead of raising 403.
        link_dist = self.root / "dist_link"
        link_dist.symlink_to(self.dist, target_is_directory=True)
        sym_server = _StubServer(ui_dist_dir=self.dist, studio_state=self.state)
        sym_server.ui_dist_dir = link_dist
        h_sym = _StubHandler(sym_server)
        api_static.serve_static(
            typing.cast(http.server.BaseHTTPRequestHandler, h_sym),
            "/",
            send_json=send_json,
        )
        self.assertEqual(h_sym.status_code, 200)
        self.assertEqual(errors, [])

        # Direct symlink escape, SPA fallback symlink escape, and symlink loop all return 403.
        secret_file = self.root / "outside_secret.txt"
        secret_file.write_text("TOP_SECRET_DATA", encoding="utf-8")
        escaped_asset = self.dist / "escape.js"
        escaped_asset.symlink_to(secret_file)
        api_static.serve_static(
            typing.cast(http.server.BaseHTTPRequestHandler, _StubHandler(self.server)),
            "/escape.js",
            send_json=send_json,
        )
        self.assertEqual(errors[-1][0], 403)
        escaped_asset.unlink()

        loop_a = self.dist / "loop_a.js"
        loop_b = self.dist / "loop_b.js"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)
        api_static.serve_static(
            typing.cast(http.server.BaseHTTPRequestHandler, _StubHandler(self.server)),
            "/loop_a.js",
            send_json=send_json,
        )
        self.assertEqual(errors[-1][0], 403)
        # Emulate Python 3.13+ Path.resolve(strict=False) returning symlink loops
        # without raising so local Python 3.12 catches any regression to strict=False.
        real_resolve = pathlib.Path.resolve

        def _py313_resolve(
            self_p: pathlib.Path, *, strict: bool = False
        ) -> pathlib.Path:
            if self_p.name == "loop_a.js":
                if strict:
                    raise OSError(errno.ELOOP, "Too many levels of symbolic links")
                return self_p
            return real_resolve(self_p, strict=strict)

        with mock.patch.object(
            pathlib.Path, "resolve", side_effect=_py313_resolve, autospec=True
        ):
            api_static.serve_static(
                typing.cast(
                    http.server.BaseHTTPRequestHandler, _StubHandler(self.server)
                ),
                "/loop_a.js",
                send_json=send_json,
            )
        self.assertEqual(errors[-1][0], 403)
        loop_a.unlink()
        loop_b.unlink()

        # Broken symlink escaping dist and non-existent traversal both return 403.
        broken_escape = self.dist / "broken_escape.js"
        broken_escape.symlink_to(self.root / "nonexistent_secret.txt")
        api_static.serve_static(
            typing.cast(http.server.BaseHTTPRequestHandler, _StubHandler(self.server)),
            "/broken_escape.js",
            send_json=send_json,
        )
        self.assertEqual(errors[-1][0], 403)
        broken_escape.unlink()

        api_static.serve_static(
            typing.cast(http.server.BaseHTTPRequestHandler, _StubHandler(self.server)),
            "/../nonexistent_secret.txt",
            send_json=send_json,
        )
        self.assertEqual(errors[-1][0], 403)

        spa_dist = self.root / "spa_escape_dist"
        spa_dist.mkdir()
        (spa_dist / "index.html").symlink_to(secret_file)
        spa_server = _StubServer(ui_dist_dir=spa_dist, studio_state=self.state)
        h_spa_esc = _StubHandler(spa_server)
        api_static.serve_static(
            typing.cast(http.server.BaseHTTPRequestHandler, h_spa_esc),
            "/studio/queue",
            send_json=send_json,
        )
        self.assertEqual(errors[-1][0], 403)
        self.assertEqual(h_spa_esc.wfile.getvalue(), b"")

        # index.html disappearing/unreadable between is_file() and read_text() yields 404.
        with mock.patch.object(
            pathlib.Path,
            "read_text",
            side_effect=OSError("unreadable"),
            autospec=True,
        ):
            api_static.serve_static(
                typing.cast(
                    http.server.BaseHTTPRequestHandler, _StubHandler(self.server)
                ),
                "/",
                send_json=send_json,
            )
        self.assertEqual(errors[-1][0], 404)

        # Static asset stat() or read_bytes() OSError yields 404.
        js_file = self.dist / "app.js"
        js_file.write_bytes(b"1;")
        real_stat = pathlib.Path.stat

        def _stat_fail_second(
            self_p: pathlib.Path, *args: typing.Any, **kwargs: typing.Any
        ) -> typing.Any:
            if self_p.name == "app.js":
                raise FileNotFoundError("vanished")
            return real_stat(self_p, *args, **kwargs)

        with (
            mock.patch.object(
                pathlib.Path, "is_file", return_value=True, autospec=True
            ),
            mock.patch.object(
                pathlib.Path, "stat", side_effect=_stat_fail_second, autospec=True
            ),
        ):
            api_static.serve_static(
                typing.cast(
                    http.server.BaseHTTPRequestHandler, _StubHandler(self.server)
                ),
                "/app.js",
                send_json=send_json,
            )
        self.assertEqual(errors[-1][0], 404)

        with mock.patch.object(
            pathlib.Path,
            "read_bytes",
            side_effect=OSError("io error"),
            autospec=True,
        ):
            api_static.serve_static(
                typing.cast(
                    http.server.BaseHTTPRequestHandler, _StubHandler(self.server)
                ),
                "/app.js",
                send_json=send_json,
            )
        self.assertEqual(errors[-1][0], 404)

        # Media file removed between media.resolve() and path.stat() yields 404.
        media_file = self.root / "vanishing.wav"
        media_file.write_bytes(b"RIFF")
        media_id = self.state.media.register(media_file)

        errors.clear()
        with (
            mock.patch.object(
                pathlib.Path, "is_file", return_value=True, autospec=True
            ),
            mock.patch.object(
                pathlib.Path,
                "stat",
                side_effect=FileNotFoundError("vanished"),
                autospec=True,
            ),
        ):
            api_static.serve_media(
                typing.cast(
                    http.server.BaseHTTPRequestHandler, _StubHandler(self.server)
                ),
                media_id,
                send_json=send_json,
            )
        self.assertEqual([code for code, _ in errors], [404])

        # Range stream hitting early EOF (file truncated mid-read) exits cleanly.
        trunc_file = self.root / "shrunk.wav"
        trunc_file.write_bytes(b"0123456789ABCDEF")
        trunc_id = self.state.media.register(trunc_file)
        h_trunc = _StubHandler(self.server, headers={"Range": "bytes=0-7"})
        with mock.patch.object(
            pathlib.Path, "open", return_value=io.BytesIO(b"AB"), autospec=True
        ):
            api_static.serve_media(
                typing.cast(http.server.BaseHTTPRequestHandler, h_trunc),
                trunc_id,
                send_json=send_json,
            )
        self.assertEqual(h_trunc.status_code, 206)
        self.assertEqual(h_trunc.wfile.getvalue(), b"AB")


if __name__ == "__main__":
    unittest.main()
