"""Localhost HTTP + SSE API server for StepCOVNet Desktop Studio."""

from __future__ import annotations

import hmac
import http.server
import json
import mimetypes
import os
import pathlib
import queue
import re
import secrets
import subprocess
import sys
import threading
import typing
import urllib.parse

from stepcovnet.core import wsl_gpu
from stepcovnet.generator import (
    desktop_dialogs,
    desktop_models,
    desktop_sm,
    desktop_state,
)

TOKEN_HEADER = "X-StepCOVNet-Token"
DEFAULT_UI_DIST_DIR = pathlib.Path(__file__).resolve().parent / "desktop_ui_dist"
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_STREAM_CHUNK_BYTES = 64 * 1024
_SSE_HEARTBEAT_SEC = 1.0
_STATIC_MIME_TYPES: dict[str, str] = {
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


def reveal_in_file_manager(target_path: str | pathlib.Path) -> bool:
    """Open the OS file manager displaying ``target_path``.

    Args:
        target_path: Existing file or directory path to reveal.

    Returns:
        ``True`` if the platform opener was invoked, ``False`` otherwise.
    """
    raw = str(target_path)
    if raw.startswith("\\\\") or raw.startswith("//"):
        return False
    path = pathlib.Path(raw)
    if not path.exists():
        return False
    target = path if path.is_dir() else path.parent
    try:
        if sys.platform.startswith("win"):
            if path.is_file():
                subprocess.Popen(["explorer", f"/select,{path}"])
            else:
                os.startfile(str(target))  # type: ignore[attr-defined]  # noqa: S606
            return True
        if sys.platform == "darwin":
            args = (
                ["open", "-R", str(path)] if path.is_file() else ["open", str(target)]
            )
            subprocess.Popen(args)
            return True
        if wsl_gpu.is_running_in_wsl():
            wslpath = subprocess.run(
                ["wslpath", "-w", str(target)],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if wslpath.returncode == 0 and wslpath.stdout.strip():
                subprocess.Popen(["explorer.exe", wslpath.stdout.strip()])
                return True
        subprocess.Popen(["xdg-open", str(target)])
        return True
    except OSError:
        return False


def _inject_token_into_html(
    html: str,
    token: str,
    *,
    dev_reload: bool = False,
) -> str:
    """Inject ``window.__STEPCOVNET_TOKEN__`` (and optional dev auto-reload) cleanly."""
    reload_js = (
        ";(function(){var s=null;setInterval(function(){"
        "fetch('/api/dev/stamp',{headers:{'X-StepCOVNet-Token':window.__STEPCOVNET_TOKEN__||''}})"
        ".then(function(r){if(r.status===401){window.location.reload();return null;}"
        "return r.ok?r.json():null;})"
        ".then(function(d){if(!d||!d.stamp)return;if(s===null){s=d.stamp;}"
        "else if(d.stamp!==s){window.location.reload();}}).catch(function(){});"
        "},1000);})();"
        if dev_reload
        else ""
    )
    snippet = (
        f"<script>window.__STEPCOVNET_TOKEN__={json.dumps(token)};{reload_js}</script>"
    )
    lower = html.lower()
    head_close = lower.find("</head>")
    if head_close != -1:
        return f"{html[:head_close]}{snippet}{html[head_close:]}"
    return f"{snippet}{html}"


def _parse_range_header(
    header_val: str,
    total_size: int,
) -> tuple[int, int] | None:
    """Parse an HTTP ``Range: bytes=...`` header for a file of ``total_size``.

    Args:
        header_val: Raw ``Range`` header value.
        total_size: Total length of the target file in bytes.

    Returns:
        Inclusive ``(start, end)`` byte range, or ``None`` if invalid/unsatisfiable.
    """
    if total_size <= 0:
        return None
    match = _RANGE_RE.match(header_val.strip())
    if not match:
        return None
    raw_start, raw_end = match.group(1), match.group(2)
    if not raw_start and not raw_end:
        return None
    if not raw_start:
        suffix = int(raw_end)
        if suffix <= 0:
            return None
        start = max(0, total_size - suffix)
        return (start, total_size - 1)
    start = int(raw_start)
    end = int(raw_end) if raw_end else total_size - 1
    if start >= total_size or end < start:
        return None
    return (start, min(end, total_size - 1))


def _format_sse(event_name: str, payload: dict[str, typing.Any]) -> bytes:
    """Serialize one Server-Sent Event frame as UTF-8 bytes."""
    body = json.dumps(payload, separators=(",", ":"))
    return f"event: {event_name}\ndata: {body}\n\n".encode()


class _StudioHTTPServer(http.server.ThreadingHTTPServer):
    """ThreadingHTTPServer carrying Desktop Studio state and auth token."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[http.server.BaseHTTPRequestHandler],
        *,
        state: desktop_state.DesktopState,
        token: str,
        ui_dist_dir: pathlib.Path,
        stop_event: threading.Event,
    ) -> None:
        super().__init__(server_address, handler_cls)
        self.studio_state = state
        self.auth_token = token
        self.ui_dist_dir = ui_dist_dir.resolve()
        self.stop_event = stop_event
        self.bound_port = int(self.server_address[1])


def _make_handler() -> type[http.server.BaseHTTPRequestHandler]:
    """Create the request handler class bound to :class:`_StudioHTTPServer`."""

    class _DesktopRequestHandler(http.server.BaseHTTPRequestHandler):
        """HTTP/SSE handler enforcing localhost Host, Origin, and token auth."""

        protocol_version = "HTTP/1.1"
        server: _StudioHTTPServer  # type: ignore[assignment]

        def log_message(self, format: str, *args: typing.Any) -> None:  # noqa: A002
            """Silence default stderr HTTP access logging."""

        def _allowed_hosts(self) -> set[str]:
            port = self.server.bound_port
            return {f"127.0.0.1:{port}", f"localhost:{port}"}

        def _allowed_origins(self) -> set[str]:
            port = self.server.bound_port
            return {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

        def _validate_host_and_origin(self) -> bool:
            host = (self.headers.get("Host") or "").strip().lower()
            if host not in self._allowed_hosts():
                self._send_json(403, {"error": "Invalid Host header."})
                return False
            origin = (self.headers.get("Origin") or "").strip().lower()
            if origin and origin not in self._allowed_origins():
                self._send_json(403, {"error": "Invalid Origin header."})
                return False
            return True

        def _validate_token(self, query: dict[str, list[str]]) -> bool:
            provided = (self.headers.get(TOKEN_HEADER) or "").strip()
            if not provided:
                vals = query.get("token")
                provided = vals[0].strip() if vals else ""
            if not provided or not hmac.compare_digest(
                provided, self.server.auth_token
            ):
                self._send_json(401, {"error": "Unauthorized."})
                return False
            return True

        def _send_json(self, status: int, payload: dict[str, typing.Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def _read_json_body(self) -> dict[str, typing.Any] | None:
            raw_len = (self.headers.get("Content-Length") or "0").strip()
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length."})
                return None
            if length < 0 or length > 16 * 1024 * 1024:
                self._send_json(400, {"error": "Invalid request body size."})
                return None
            if length == 0:
                return {}
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                self._send_json(400, {"error": "Invalid JSON body."})
                return None
            if not isinstance(parsed, dict):
                self._send_json(400, {"error": "Expected JSON object body."})
                return None
            return parsed

        def _begin_sse(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.flush()

        def _write_sse(self, event_name: str, payload: dict[str, typing.Any]) -> bool:
            try:
                self.wfile.write(_format_sse(event_name, payload))
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        def _write_sse_comment(self) -> bool:
            try:
                self.wfile.write(b": keepalive\n\n")
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        def _serve_static(self, rel_path: str) -> None:
            dist = self.server.ui_dist_dir
            cleaned = rel_path.lstrip("/")
            if not cleaned:
                cleaned = "index.html"
            if "\x00" in cleaned:
                self._send_json(400, {"error": "Invalid path."})
                return
            candidate = (dist / cleaned).resolve()
            try:
                candidate.relative_to(dist)
            except ValueError:
                self._send_json(403, {"error": "Forbidden."})
                return
            if not candidate.is_file():
                # SPA fallback for client routes without file extensions.
                if "." not in pathlib.PurePosixPath(cleaned).name:
                    candidate = dist / "index.html"
                if not candidate.is_file():
                    self._send_json(404, {"error": "Frontend build not found."})
                    return

            if candidate.name == "index.html":
                html = candidate.read_text(encoding="utf-8")
                dev_reload = os.environ.get("STEPCOVNET_DESKTOP_DEV_RELOAD") == "1"
                body = _inject_token_into_html(
                    html, self.server.auth_token, dev_reload=dev_reload
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                return

            data = candidate.read_bytes()
            mime = _STATIC_MIME_TYPES.get(candidate.suffix.lower())
            if not mime:
                mime, _ = mimetypes.guess_type(candidate.name)
            self.send_response(200)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def _serve_media(self, media_id: str) -> None:
            path = self.server.studio_state.media.resolve(media_id)
            if path is None:
                self._send_json(404, {"error": "Media not found."})
                return
            total_size = int(path.stat().st_size)
            mime = self.server.studio_state.media.guess_mime_type(path)
            range_header = self.headers.get("Range")
            if range_header:
                byte_range = _parse_range_header(range_header, total_size)
                if byte_range is None:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total_size}")
                    self.send_header("Content-Length", "0")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    return
                start, end = byte_range
                length = end - start + 1
                self.send_response(206)
                self.send_header("Content-Type", mime)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
                self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    with path.open("rb") as f:
                        f.seek(start)
                        remaining = length
                        while remaining > 0:
                            chunk = f.read(min(_STREAM_CHUNK_BYTES, remaining))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                return

            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(total_size))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                with path.open("rb") as f:
                    while True:
                        chunk = f.read(_STREAM_CHUNK_BYTES)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def _stream_job_events(self, job_id: str) -> None:
            state = self.server.studio_state
            sub = state.jobs.subscribe(job_id)
            if sub is None:
                self._send_json(404, {"error": "Job not found."})
                return
            self._begin_sse()
            try:
                while not self.server.stop_event.is_set():
                    try:
                        item = sub.get(timeout=_SSE_HEARTBEAT_SEC)
                    except queue.Empty:
                        if not self._write_sse_comment():
                            break
                        continue
                    if item is None:
                        break
                    ev_name, payload = item
                    if not self._write_sse(ev_name, payload):
                        break
            finally:
                state.jobs.unsubscribe(job_id, sub)

        def _stream_queue_events(self) -> None:
            state = self.server.studio_state
            sub = state.queue.subscribe()
            self._begin_sse()
            try:
                while not self.server.stop_event.is_set():
                    try:
                        snap = sub.get(timeout=_SSE_HEARTBEAT_SEC)
                    except queue.Empty:
                        if not self._write_sse_comment():
                            break
                        continue
                    if not self._write_sse("queue", snap):
                        break
            finally:
                state.queue.unsubscribe(sub)

        def _stream_download_events(self, dl_id: str) -> None:
            state = self.server.studio_state
            sub = state.downloads.subscribe(dl_id)
            if sub is None:
                self._send_json(404, {"error": "Download not found."})
                return
            self._begin_sse()
            try:
                while not self.server.stop_event.is_set():
                    try:
                        snap = sub.get(timeout=_SSE_HEARTBEAT_SEC)
                    except queue.Empty:
                        if not self._write_sse_comment():
                            break
                        continue
                    if snap is None:
                        break
                    if not self._write_sse("download", snap):
                        break
            finally:
                state.downloads.unsubscribe(dl_id, sub)

        def do_GET(self) -> None:  # noqa: N802
            if not self._validate_host_and_origin():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)
            if not path.startswith("/api/"):
                self._serve_static(path)
                return
            if not self._validate_token(query):
                return

            state = self.server.studio_state
            if path == "/api/bootstrap":
                self._send_json(
                    200, state.bootstrap_payload(token=self.server.auth_token)
                )
                return
            if path == "/api/dev/stamp":
                idx = self.server.ui_dist_dir / "index.html"
                stamp = str(idx.stat().st_mtime_ns) if idx.is_file() else "0"
                self._send_json(200, {"stamp": stamp})
                return
            if path == "/api/queue":
                self._send_json(200, state.queue.snapshot())
                return
            if path == "/api/queue/events":
                self._stream_queue_events()
                return
            if path == "/api/models":
                overview = desktop_models.get_models_overview(
                    state.session_cache,
                    app_root=state.app_root,
                    force_cpu=bool(state.prefs.settings.force_cpu),
                )
                self._send_json(200, overview)
                return
            if m := re.fullmatch(r"/api/jobs/([^/]+)/events", path):
                self._stream_job_events(m.group(1))
                return
            if m := re.fullmatch(r"/api/models/download/([^/]+)/events", path):
                self._stream_download_events(m.group(1))
                return
            if m := re.fullmatch(r"/api/media/([^/]+)", path):
                self._serve_media(m.group(1))
                return
            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._validate_host_and_origin():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)
            if not path.startswith("/api/"):
                self._send_json(404, {"error": "Not found."})
                return
            if not self._validate_token(query):
                return
            body = self._read_json_body()
            if body is None:
                return

            state = self.server.studio_state
            try:
                if self._handle_post_core(path, body, state):
                    return
                if self._handle_post_queue(path, body, state):
                    return
                if self._handle_post_models(path, body, state):
                    return
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except FileNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except RuntimeError as exc:
                self._send_json(503, {"error": str(exc)})
                return
            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

        def _handle_post_core(
            self,
            path: str,
            body: dict[str, typing.Any],
            state: desktop_state.DesktopState,
        ) -> bool:
            if path == "/api/prefs":
                updated = state.update_prefs(body)
                self._send_json(200, updated.to_dict())
                return True
            if path == "/api/track/inspect":
                audio_path = str(body.get("audio_path") or "").strip()
                if not audio_path:
                    raise ValueError("Missing audio_path.")
                info = desktop_state.inspect_track(
                    audio_path,
                    media_registry=state.media,
                    cache_dir=state.cache_dir,
                )
                self._send_json(200, info)
                return True
            if path == "/api/jobs":
                output_dir = str(body.get("output_dir") or "").strip()
                settings = state.merged_settings(
                    body.get("settings")
                    if isinstance(body.get("settings"), dict)
                    else None
                )
                snap = state.jobs.start_job(
                    audio_path=str(body.get("audio_path") or ""),
                    output_dir=output_dir,
                    settings=settings,
                    title=body.get("title"),
                    artist=body.get("artist"),
                    subtitle=body.get("subtitle"),
                    pack_name=body.get("pack_name"),
                )
                self._send_json(202, {"job_id": snap["job_id"], "job": snap})
                return True
            if m := re.fullmatch(r"/api/jobs/([^/]+)/cancel", path):
                snap = state.jobs.cancel_job(m.group(1))
                if snap is None:
                    self._send_json(404, {"error": "Job not found."})
                else:
                    self._send_json(200, {"ok": True, "job": snap})
                return True
            if m := re.fullmatch(r"/api/charts/([^/]+)/polish", path):
                chart = state.get_chart(m.group(1))
                if chart is None:
                    self._send_json(404, {"error": "Chart not found."})
                    return True
                updated = desktop_sm.apply_quick_polish(
                    chart,
                    offset_delta_ms=body.get("offset_delta_ms"),
                    offset_sec=body.get("offset_sec"),
                    title=body.get("title"),
                    artist=body.get("artist"),
                    subtitle=body.get("subtitle"),
                    cover_image_path=body.get("cover_image_path"),
                    register_media=state.media.media_url,
                )
                hydrated = state.hydrate_chart(updated)
                state.record_chart(hydrated)
                self._send_json(200, hydrated)
                return True
            if m := re.fullmatch(r"/api/charts/([^/]+)/save", path):
                output_dir = str(body.get("output_dir") or "").strip()
                if not output_dir:
                    raise ValueError("Please choose an output folder.")
                export_folder = (
                    bool(body["export_song_folder"])
                    if "export_song_folder" in body
                    and body["export_song_folder"] is not None
                    else None
                )
                saved = state.save_chart(
                    m.group(1),
                    output_dir,
                    export_song_folder=export_folder,
                )
                if saved is None:
                    self._send_json(404, {"error": "Chart not found."})
                    return True
                self._send_json(200, saved)
                return True
            if m := re.fullmatch(r"/api/charts/([^/]+)/open", path):
                chart = state.get_chart(m.group(1))
                if chart is None:
                    self._send_json(404, {"error": "Chart not found."})
                    return True
                self._send_json(200, {"ok": True, "chart": state.hydrate_chart(chart)})
                return True
            if m := re.fullmatch(r"/api/charts/([^/]+)/export-zip", path):
                chart = state.get_chart(m.group(1))
                if chart is None:
                    self._send_json(404, {"error": "Chart not found."})
                    return True
                dest_path = str(body.get("dest_path") or "").strip()
                if not dest_path:
                    raise ValueError("Missing dest_path.")
                zipped = desktop_sm.export_chart_zip(chart, dest_path)
                self._send_json(200, {"ok": True, "zip_path": str(zipped)})
                return True
            if path == "/api/system/reveal":
                target = str(body.get("path") or "").strip()
                if not target:
                    raise ValueError("Missing path.")
                ok = reveal_in_file_manager(target)
                self._send_json(200, {"ok": ok})
                return True
            if path == "/api/dialogs/pick-file":
                kind = str(body.get("kind") or "audio").strip()
                title = body.get("title")
                picked = desktop_dialogs.pick_file(
                    kind, title=str(title) if title else None
                )
                self._send_json(200, {"path": picked})
                return True
            if path == "/api/dialogs/pick-files":
                kind = str(body.get("kind") or "audio").strip()
                title = body.get("title")
                picked_list = desktop_dialogs.pick_files(
                    kind, title=str(title) if title else None
                )
                self._send_json(200, {"paths": picked_list})
                return True
            if path == "/api/dialogs/pick-folder":
                title = str(body.get("title") or "Select Output Folder")
                picked = desktop_dialogs.pick_folder(title=title)
                self._send_json(200, {"path": picked})
                return True
            if path == "/api/dialogs/save-zip":
                default_name = str(body.get("default_name") or "chart.zip")
                picked = desktop_dialogs.save_zip(default_name=default_name)
                self._send_json(200, {"path": picked})
                return True
            return False

        def _handle_post_queue(
            self,
            path: str,
            body: dict[str, typing.Any],
            state: desktop_state.DesktopState,
        ) -> bool:
            if path == "/api/queue/add":
                raw_paths = body.get("paths")
                if not isinstance(raw_paths, list):
                    raise ValueError("paths must be a list of strings.")
                snap = state.queue.add_paths(
                    [str(p) for p in raw_paths],
                    pack_name=body.get("pack_name"),
                    output_dir=body.get("output_dir"),
                )
                self._send_json(200, snap)
                return True
            if path == "/api/queue/start":
                settings = state.merged_settings(
                    body.get("settings")
                    if isinstance(body.get("settings"), dict)
                    else None
                )
                snap = state.queue.start(
                    settings=settings,
                    pack_name=body.get("pack_name"),
                    output_dir=body.get("output_dir"),
                )
                self._send_json(200, snap)
                return True
            if path == "/api/queue/pause":
                self._send_json(200, state.queue.pause())
                return True
            if path == "/api/queue/cancel":
                self._send_json(200, state.queue.cancel())
                return True
            if path == "/api/queue/clear":
                self._send_json(200, state.queue.clear())
                return True
            if m := re.fullmatch(r"/api/queue/retry/([^/]+)", path):
                self._send_json(200, state.queue.retry_item(m.group(1)))
                return True
            if m := re.fullmatch(r"/api/queue/remove/([^/]+)", path):
                self._send_json(200, state.queue.remove_item(m.group(1)))
                return True
            return False

        def _handle_post_models(
            self,
            path: str,
            body: dict[str, typing.Any],
            state: desktop_state.DesktopState,
        ) -> bool:
            if path == "/api/models/download":
                preset = str(body.get("preset") or "").strip() or "default"
                snap = state.downloads.start(preset)
                self._send_json(
                    202,
                    {"download_id": snap["download_id"], "status": snap["status"]},
                )
                return True
            if path == "/api/models/import":
                folder = str(body.get("folder_path") or "").strip()
                if not folder:
                    raise ValueError("Missing folder_path.")
                imported = desktop_models.import_local_models_folder(
                    folder, app_root=state.app_root
                )
                overview = desktop_models.get_models_overview(
                    state.session_cache,
                    app_root=state.app_root,
                    force_cpu=bool(state.prefs.settings.force_cpu),
                )
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "imported_files": len(imported),
                        "imported_paths": imported,
                        "models": overview,
                    },
                )
                return True
            if path == "/api/models/unload":
                state.session_cache.unload()
                overview = desktop_models.get_models_overview(
                    state.session_cache,
                    app_root=state.app_root,
                    force_cpu=bool(state.prefs.settings.force_cpu),
                )
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "session": state.session_cache.status(),
                        "models": overview,
                    },
                )
                return True
            if path == "/api/models/cache/clear":
                removed = desktop_models.clear_desktop_cache()
                overview = desktop_models.get_models_overview(
                    state.session_cache,
                    app_root=state.app_root,
                    force_cpu=bool(state.prefs.settings.force_cpu),
                )
                self._send_json(
                    200,
                    {"ok": True, "removed_files": removed, "models": overview},
                )
                return True
            return False

    return _DesktopRequestHandler


class DesktopApiServer:
    """Lifecycle wrapper around the localhost ``ThreadingHTTPServer``.

    Attributes:
        state: Underlying :class:`DesktopState` instance.
        token: 256-bit per-launch session token.
        host: Bound host address (always ``"127.0.0.1"``).
        port: Ephemeral port assigned by the OS.
        url: Full base URL for the Studio UI.
    """

    def __init__(
        self,
        state: desktop_state.DesktopState | None = None,
        *,
        ui_dist_dir: str | pathlib.Path | None = None,
        token: str | None = None,
        port: int = 0,
    ) -> None:
        self.token = token or secrets.token_urlsafe(32)
        self.state = state if state is not None else desktop_state.DesktopState()
        self.state.set_token(self.token)
        self._ui_dist_dir = (
            pathlib.Path(ui_dist_dir)
            if ui_dist_dir is not None
            else DEFAULT_UI_DIST_DIR
        )
        self.stop_event = threading.Event()
        self._httpd = _StudioHTTPServer(
            ("127.0.0.1", int(port)),
            _make_handler(),
            state=self.state,
            token=self.token,
            ui_dist_dir=self._ui_dist_dir,
            stop_event=self.stop_event,
        )
        self._thread: threading.Thread | None = None
        self.host = "127.0.0.1"
        self.port = self._httpd.bound_port

    @property
    def url(self) -> str:
        """Base localhost URL serving the Studio UI and API."""
        return f"http://{self.host}:{self.port}/"

    def start(self) -> DesktopApiServer:
        """Start serving requests in a background daemon thread."""
        if self._thread is not None and self._thread.is_alive():
            return self
        self.stop_event.clear()
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        """Signal SSE streams to close and shut down the HTTP server cleanly."""
        self.stop_event.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


__all__ = [
    "DEFAULT_UI_DIST_DIR",
    "DesktopApiServer",
    "TOKEN_HEADER",
    "reveal_in_file_manager",
]
