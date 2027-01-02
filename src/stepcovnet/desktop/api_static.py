"""Static UI asset caching and HTTP Range media streaming for Desktop Studio."""

from __future__ import annotations

import http.server
import mimetypes
import os
import pathlib
import threading
import typing
from typing import TYPE_CHECKING

from stepcovnet.desktop import api_security

if TYPE_CHECKING:
    from stepcovnet.desktop import state as desktop_state

    class _StaticServer(typing.Protocol):
        """Structural contract of ``_StudioHTTPServer`` needed for static/media I/O."""

        ui_dist_dir: pathlib.Path
        studio_state: desktop_state.DesktopState
        auth_token: str
        static_cache_lock: threading.Lock
        static_cache: dict[pathlib.Path, tuple[int, int, bytes, str]]


_STREAM_CHUNK_BYTES = 64 * 1024
STATIC_MIME_TYPES: dict[str, str] = {
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
    ".wasm": "application/wasm",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}


def _resolve_under_dist(
    dist: pathlib.Path, target: pathlib.Path
) -> pathlib.Path | None:
    """Resolve ``target`` and verify it stays strictly within ``dist``.

    Args:
        dist: Resolved static UI distribution root directory.
        target: Candidate file path beneath ``dist``.

    Returns:
        Resolved path inside ``dist``, or ``None`` on traversal, escape, or loop.
    """
    try:
        try:
            resolved = target.resolve(strict=True)
        except FileNotFoundError:
            resolved = target.resolve(strict=False)
        resolved.relative_to(dist)
    except (ValueError, OSError, RuntimeError):
        return None
    return resolved


def serve_static(
    handler: http.server.BaseHTTPRequestHandler,
    rel_path: str,
    *,
    send_json: api_security.SendJsonFn,
) -> None:
    """Serve bundled Studio UI assets and token-injected ``index.html``.

    Args:
        handler: Active HTTP request handler bound to ``_StudioHTTPServer``.
        rel_path: Request path relative to ``ui_dist_dir``.
        send_json: JSON error response callback.
    """
    server = typing.cast("_StaticServer", handler.server)
    dist: pathlib.Path = server.ui_dist_dir.resolve()
    cleaned = rel_path.lstrip("/")
    if not cleaned:
        cleaned = "index.html"
    if "\x00" in cleaned:
        send_json(400, {"error": "Invalid path."})
        return
    candidate = _resolve_under_dist(dist, dist / cleaned)
    if candidate is None:
        send_json(403, {"error": "Forbidden."})
        return
    if not candidate.is_file():
        # SPA fallback for client routes without file extensions.
        if "." not in pathlib.PurePosixPath(cleaned).name:
            spa_candidate = _resolve_under_dist(dist, dist / "index.html")
            if spa_candidate is None:
                send_json(403, {"error": "Forbidden."})
                return
            candidate = spa_candidate
        if not candidate.is_file():
            send_json(404, {"error": "Frontend build not found."})
            return

    if candidate.name == "index.html":
        try:
            html = candidate.read_text(encoding="utf-8")
        except OSError:
            send_json(404, {"error": "Frontend build not found."})
            return
        dev_reload = os.environ.get("STEPCOVNET_DESKTOP_DEV_RELOAD") == "1"
        bootstrap = server.studio_state.bootstrap_payload(
            token=server.auth_token,
            fast=True,
        )
        body = api_security.inject_token_into_html(
            html,
            server.auth_token,
            dev_reload=dev_reload,
            bootstrap=bootstrap,
        ).encode("utf-8")
        handler.send_response(200)
        handler.send_header("Content-Type", "text/html; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("X-Content-Type-Options", "nosniff")
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(body)
        return

    try:
        st = candidate.stat()
    except OSError:
        send_json(404, {"error": "Frontend build not found."})
        return
    cache_sig = (int(st.st_mtime_ns), int(st.st_size))
    with server.static_cache_lock:
        cached_entry = server.static_cache.get(candidate)
    if cached_entry is not None and cached_entry[:2] == cache_sig:
        data, mime = cached_entry[2], cached_entry[3]
    else:
        try:
            data = candidate.read_bytes()
        except OSError:
            send_json(404, {"error": "Frontend build not found."})
            return
        mime = STATIC_MIME_TYPES.get(candidate.suffix.lower())
        if not mime:
            mime, _ = mimetypes.guess_type(candidate.name)
        mime = mime or "application/octet-stream"
        with server.static_cache_lock:
            server.static_cache[candidate] = (
                cache_sig[0],
                cache_sig[1],
                data,
                mime,
            )
    handler.send_response(200)
    handler.send_header("Content-Type", mime)
    handler.send_header("Content-Length", str(len(data)))
    rel_parts = candidate.relative_to(dist).parts
    if len(rel_parts) > 1 and rel_parts[0] == "assets":
        handler.send_header("Cache-Control", "public, max-age=31536000, immutable")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(data)


def serve_media(
    handler: http.server.BaseHTTPRequestHandler,
    media_id: str,
    *,
    send_json: api_security.SendJsonFn,
) -> None:
    """Stream a whitelisted local audio/image file with HTTP Range support.

    Args:
        handler: Active HTTP request handler bound to ``_StudioHTTPServer``.
        media_id: Opaque media identifier registered in :class:`MediaRegistry`.
        send_json: JSON error response callback.
    """
    server = typing.cast("_StaticServer", handler.server)
    path = server.studio_state.media.resolve(media_id)
    if path is None:
        send_json(404, {"error": "Media not found."})
        return
    try:
        total_size = int(path.stat().st_size)
    except OSError:
        send_json(404, {"error": "Media not found."})
        return
    mime = server.studio_state.media.guess_mime_type(path)
    range_header = handler.headers.get("Range")
    if range_header:
        byte_range = api_security.parse_range_header(range_header, total_size)
        if byte_range is None:
            handler.send_response(416)
            handler.send_header("Content-Range", f"bytes */{total_size}")
            handler.send_header("Content-Length", "0")
            handler.send_header("Connection", "close")
            handler.end_headers()
            return
        start, end = byte_range
        length = end - start + 1
        handler.send_response(206)
        handler.send_header("Content-Type", mime)
        handler.send_header("Accept-Ranges", "bytes")
        handler.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
        handler.send_header("Content-Length", str(length))
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("X-Content-Type-Options", "nosniff")
        handler.send_header("Connection", "close")
        handler.end_headers()
        try:
            with path.open("rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(_STREAM_CHUNK_BYTES, remaining))
                    if not chunk:
                        break
                    handler.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return
        return

    handler.send_response(200)
    handler.send_header("Content-Type", mime)
    handler.send_header("Accept-Ranges", "bytes")
    handler.send_header("Content-Length", str(total_size))
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.send_header("Connection", "close")
    handler.end_headers()
    try:
        with path.open("rb") as f:
            while True:
                chunk = f.read(_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                handler.wfile.write(chunk)
    except (BrokenPipeError, ConnectionResetError, OSError):
        return


__all__ = [
    "STATIC_MIME_TYPES",
    "serve_media",
    "serve_static",
]
