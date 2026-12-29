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
import string
import subprocess
import sys
import tempfile
import threading
import typing
import urllib.parse

from stepcovnet.core import wsl_gpu
from stepcovnet.desktop import accel as desktop_accel
from stepcovnet.desktop import dialogs as desktop_dialogs
from stepcovnet.desktop import logs as desktop_logs
from stepcovnet.desktop import models as desktop_models
from stepcovnet.desktop import sm as desktop_sm
from stepcovnet.desktop import state as desktop_state
from stepcovnet.desktop import updates as desktop_updates
from stepcovnet.generator import presets

TOKEN_HEADER = "X-StepCOVNet-Token"
DEFAULT_UI_DIST_DIR = pathlib.Path(__file__).resolve().parent / "ui_dist"
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_STREAM_CHUNK_BYTES = 64 * 1024
SSE_HEARTBEAT_SEC = 1.0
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
_DIALOG_KIND_ALLOWLIST: dict[str, str] = {
    "audio": "audio",
    "model": "model",
    "image": "image",
}
_DIALOG_TITLE_ALLOWLIST: dict[str, str] = {
    "Select Audio File": "Select Audio File",
    "Select Audio Files": "Select Audio Files",
    "Select Output Folder": "Select Output Folder",
    "Select Auto-Save Folder": "Select Auto-Save Folder",
    "Select Batch Output Folder": "Select Batch Output Folder",
    "Save Chart To Folder": "Save Chart To Folder",
    "Select Audio Folder": "Select Audio Folder",
    "Select Models Folder": "Select Models Folder",
    "Select Model (.pt)": "Select Model (.pt)",
    "Select Cover Image": "Select Cover Image",
    "Select Banner Image": "Select Banner Image",
    "Select Background Image": "Select Background Image",
    "Export ZIP": "Export ZIP",
}


def _lexical_abs_normpath(raw: str) -> str:
    """Return a lexically normalized absolute path without touching the filesystem."""
    p = pathlib.Path(raw)
    abs_p = p if p.is_absolute() else pathlib.Path.cwd() / p
    return os.path.normpath(str(abs_p))


def _allowed_local_roots(state: desktop_state.DesktopState) -> tuple[str, ...]:
    """Return canonical allowed root directories for local Desktop Studio paths."""
    candidates: list[str] = [
        str(pathlib.Path.home()),
        tempfile.gettempdir(),
        str(state.app_root),
        str(state.cache_dir),
    ]
    if sys.platform == "win32":
        for drive in string.ascii_uppercase:
            drive_root = f"{drive}:\\"
            if pathlib.Path(drive_root).is_dir():
                candidates.append(drive_root)
    elif sys.platform == "darwin":
        candidates.append("/Volumes")
    else:
        candidates.extend(("/mnt", "/media", "/run/media"))
    roots: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        for variant in (
            _lexical_abs_normpath(raw),
            os.path.normpath(os.path.realpath(raw)),
        ):
            if variant not in seen:
                seen.add(variant)
                roots.append(variant)
    return tuple(roots)


def _validate_local_path(
    raw_path: str,
    *,
    allowed_roots: tuple[str, ...],
    field_name: str = "path",
) -> str:
    """Normalize ``raw_path`` and ensure it stays within ``allowed_roots``."""
    clean = str(raw_path or "").strip()
    if not clean or "\x00" in clean:
        raise ValueError(f"Invalid {field_name}.")
    if clean.startswith("\\\\") or clean.startswith("//"):
        raise ValueError(f"Network UNC paths are not allowed for {field_name}.")
    if clean == "~":
        clean = str(pathlib.Path.home())
    elif clean.startswith(("~/", "~\\")):
        suffix = re.sub(r"^[/\\]+", "", clean[2:])
        clean = f"{pathlib.Path.home()}{os.sep}{suffix}"
    p = pathlib.Path(clean)
    abs_p = p if p.is_absolute() else pathlib.Path.cwd() / p
    normalized = os.path.normpath(str(abs_p))
    for root in allowed_roots:
        if normalized == root:
            return os.path.normpath(os.path.realpath(root))
        prefix = root if root.endswith(os.sep) else root + os.sep
        if normalized.startswith(prefix):
            resolved = os.path.normpath(os.path.realpath(normalized))
            for cand_root in allowed_roots:
                real_root = os.path.normpath(os.path.realpath(cand_root))
                if resolved == real_root:
                    return real_root
                real_prefix = (
                    real_root if real_root.endswith(os.sep) else real_root + os.sep
                )
                if resolved.startswith(real_prefix):
                    return resolved
            break
    raise ValueError(f"Path outside allowed local directories for {field_name}.")


def _validate_preset_name(raw_preset: object) -> str:
    """Validate ``preset`` against known built-in preset identifiers."""
    clean = str(raw_preset or "").strip() or "default"
    allowed = {presets.CUSTOM_PRESET_NAME, "default", *presets.list_presets()}
    if clean not in allowed:
        raise ValueError(f"Unknown preset: {clean!r}.")
    return clean


def _sanitize_prefs_patch(
    body: dict[str, typing.Any],
    *,
    allowed_roots: tuple[str, ...],
) -> dict[str, typing.Any]:
    """Validate optional path and preset fields inside a ``POST /api/prefs`` patch."""
    sanitized = dict(body)
    raw_saved = sanitized.get("saved_output_dir")
    if isinstance(raw_saved, str) and raw_saved.strip():
        sanitized["saved_output_dir"] = _validate_local_path(
            raw_saved, allowed_roots=allowed_roots, field_name="saved_output_dir"
        )
    raw_settings = sanitized.get("settings")
    if isinstance(raw_settings, dict):
        clean_settings = dict(raw_settings)
        if "preset" in clean_settings and clean_settings["preset"] is not None:
            clean_settings["preset"] = _validate_preset_name(clean_settings["preset"])
        for key in ("onset_model_path", "arrow_model_path"):
            raw_val = clean_settings.get(key)
            if isinstance(raw_val, str) and raw_val.strip():
                clean_settings[key] = _validate_local_path(
                    raw_val, allowed_roots=allowed_roots, field_name=key
                )
        sanitized["settings"] = clean_settings
    return sanitized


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
            if path.is_file():
                subprocess.Popen(["open", "-R", str(path)])
            else:
                subprocess.Popen(["open", str(target)])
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
        host_env = _host_subprocess_env()
        if host_env is not None:
            subprocess.Popen(["xdg-open", str(target)], env=host_env)
        else:
            subprocess.Popen(["xdg-open", str(target)])
        return True
    except OSError:
        return False


def _host_subprocess_env() -> dict[str, str] | None:
    """Return environment with bundled AppImage ``usr/lib`` stripped from ``LD_LIBRARY_PATH``."""
    orig_ld = os.environ.get("STEPCOVNET_ORIG_LD_LIBRARY_PATH")
    if orig_ld is None:
        return None
    env = dict(os.environ)
    if orig_ld:
        env["LD_LIBRARY_PATH"] = orig_ld
    else:
        env.pop("LD_LIBRARY_PATH", None)
    return env


def _json_for_inline_script(payload: typing.Any) -> str:
    """Serialize ``payload`` for safe embedding inside an HTML ``<script>`` tag."""
    return (
        json.dumps(payload, separators=(",", ":"))
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _inject_token_into_html(
    html: str,
    token: str,
    *,
    dev_reload: bool = False,
    bootstrap: dict[str, typing.Any] | None = None,
) -> str:
    """Inject ``window.__STEPCOVNET_TOKEN__``, initial bootstrap state, and optional dev reload."""
    bootstrap_js = (
        f"window.__STEPCOVNET_BOOTSTRAP__={_json_for_inline_script(bootstrap)};"
        if bootstrap is not None
        else ""
    )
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
        f"<script>window.__STEPCOVNET_TOKEN__={_json_for_inline_script(token)};"
        f"{bootstrap_js}{reload_js}</script>"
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
        self._static_cache_lock = threading.Lock()
        self._static_cache: dict[pathlib.Path, tuple[int, int, bytes, str]] = {}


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

        def _begin_sse(self) -> bool:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            try:
                self.end_headers()
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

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
                bootstrap = self.server.studio_state.bootstrap_payload(
                    token=self.server.auth_token,
                    fast=True,
                )
                body = _inject_token_into_html(
                    html,
                    self.server.auth_token,
                    dev_reload=dev_reload,
                    bootstrap=bootstrap,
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

            st = candidate.stat()
            cache_sig = (int(st.st_mtime_ns), int(st.st_size))
            with self.server._static_cache_lock:  # noqa: SLF001
                cached_entry = self.server._static_cache.get(candidate)  # noqa: SLF001
            if cached_entry is not None and cached_entry[:2] == cache_sig:
                data, mime = cached_entry[2], cached_entry[3]
            else:
                data = candidate.read_bytes()
                mime = _STATIC_MIME_TYPES.get(candidate.suffix.lower())
                if not mime:
                    mime, _ = mimetypes.guess_type(candidate.name)
                mime = mime or "application/octet-stream"
                with self.server._static_cache_lock:  # noqa: SLF001
                    self.server._static_cache[candidate] = (  # noqa: SLF001
                        cache_sig[0],
                        cache_sig[1],
                        data,
                        mime,
                    )
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            rel_parts = candidate.relative_to(dist).parts
            if len(rel_parts) > 1 and rel_parts[0] == "assets":
                self.send_header("Cache-Control", "public, max-age=31536000, immutable")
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

        def _stream_sse_loop(
            self,
            sub: queue.Queue[typing.Any],
            *,
            unsubscribe: typing.Callable[[], None],
            event_name: str | None = None,
            initial_event: tuple[str, dict[str, typing.Any]] | None = None,
        ) -> None:
            try:
                if not self._begin_sse():
                    return
                if initial_event is not None and not self._write_sse(
                    initial_event[0], initial_event[1]
                ):
                    return
                while not self.server.stop_event.is_set():
                    try:
                        item = sub.get(timeout=SSE_HEARTBEAT_SEC)
                    except queue.Empty:
                        if not self._write_sse_comment():
                            break
                        continue
                    if item is None:
                        break
                    ev_name, payload = (
                        (event_name, item) if event_name is not None else item
                    )
                    if not self._write_sse(ev_name, payload):
                        break
            finally:
                unsubscribe()

        def _stream_job_events(self, job_id: str) -> None:
            state = self.server.studio_state
            sub = state.jobs.subscribe(job_id)
            if sub is None:
                self._send_json(404, {"error": "Job not found."})
                return
            self._stream_sse_loop(
                sub, unsubscribe=lambda: state.jobs.unsubscribe(job_id, sub)
            )

        def _stream_queue_events(self) -> None:
            state = self.server.studio_state
            sub = state.queue.subscribe()
            self._stream_sse_loop(
                sub,
                unsubscribe=lambda: state.queue.unsubscribe(sub),
                event_name="queue",
            )

        def _stream_download_events(self, dl_id: str) -> None:
            state = self.server.studio_state
            sub = state.downloads.subscribe(dl_id)
            if sub is None:
                self._send_json(404, {"error": "Download not found."})
                return
            self._stream_sse_loop(
                sub,
                unsubscribe=lambda: state.downloads.unsubscribe(dl_id, sub),
                event_name="download",
            )

        def _stream_accel_events(self, op_id: str) -> None:
            state = self.server.studio_state
            sub = state.accel.subscribe(op_id)
            if sub is None:
                self._send_json(404, {"error": "Acceleration task not found."})
                return
            self._stream_sse_loop(
                sub,
                unsubscribe=lambda: state.accel.unsubscribe(op_id, sub),
                event_name="acceleration",
            )

        def _stream_log_events(self) -> None:
            state = self.server.studio_state
            sub, snap = state.logs.subscribe()
            self._stream_sse_loop(
                sub,
                unsubscribe=lambda: state.logs.unsubscribe(sub),
                initial_event=("snapshot", snap),
            )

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
                    cache_dir=state.cache_dir,
                )
                self._send_json(200, overview)
                return
            if path == "/api/updates":
                force_raw = str((query.get("force") or [""])[0]).strip().lower()
                force = force_raw in {"1", "true", "yes"}
                info = desktop_updates.check_for_app_update(
                    app_root=state.app_root,
                    cache_dir=state.cache_dir,
                    force=force,
                )
                self._send_json(200, info)
                return
            if path == "/api/logs":
                raw_after = str((query.get("after") or ["0"])[0]).strip()
                try:
                    after_seq = max(0, int(raw_after))
                except ValueError:
                    after_seq = 0
                self._send_json(200, state.logs.snapshot(after_seq=after_seq))
                return
            if path == "/api/logs/events":
                self._stream_log_events()
                return
            if m := re.fullmatch(r"/api/jobs/([^/]+)/events", path):
                self._stream_job_events(m.group(1))
                return
            if m := re.fullmatch(r"/api/models/download/([^/]+)/events", path):
                self._stream_download_events(m.group(1))
                return
            if m := re.fullmatch(r"/api/models/acceleration/([^/]+)/events", path):
                self._stream_accel_events(m.group(1))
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
                desktop_logs.log_event(
                    state.logs, f"Request rejected ({path}): {exc}", level="warning"
                )
                self._send_json(400, {"error": str(exc)})
                return
            except FileNotFoundError as exc:
                desktop_logs.log_event(
                    state.logs, f"Not found ({path}): {exc}", level="warning"
                )
                self._send_json(404, {"error": str(exc)})
                return
            except desktop_dialogs.DialogBusyError as exc:
                desktop_logs.log_event(
                    state.logs, f"Dialog busy ({path}): {exc}", level="warning"
                )
                self._send_json(409, {"error": str(exc)})
                return
            except RuntimeError as exc:
                desktop_logs.log_exception(state.logs, f"Request failed ({path})", exc)
                self._send_json(503, {"error": str(exc)})
                return
            self._send_json(404, {"error": f"Unknown endpoint: {path}"})

        def _handle_post_core(
            self,
            path: str,
            body: dict[str, typing.Any],
            state: desktop_state.DesktopState,
        ) -> bool:
            allowed_roots = _allowed_local_roots(state)
            if path == "/api/prefs":
                clean_patch = _sanitize_prefs_patch(body, allowed_roots=allowed_roots)
                updated = state.update_prefs(clean_patch)
                self._send_json(200, updated.to_dict())
                return True
            if path == "/api/track/inspect":
                raw_audio = str(body.get("audio_path") or "").strip()
                if not raw_audio:
                    raise ValueError("Missing audio_path.")
                audio_path = _validate_local_path(
                    raw_audio, allowed_roots=allowed_roots, field_name="audio_path"
                )
                info = desktop_state.inspect_track(
                    audio_path,
                    media_registry=state.media,
                    cache_dir=state.cache_dir,
                )
                self._send_json(200, info)
                return True
            if path == "/api/jobs":
                raw_audio = str(body.get("audio_path") or "").strip()
                audio_path = (
                    _validate_local_path(
                        raw_audio, allowed_roots=allowed_roots, field_name="audio_path"
                    )
                    if raw_audio
                    else ""
                )
                raw_out = str(body.get("output_dir") or "").strip()
                output_dir = (
                    _validate_local_path(
                        raw_out, allowed_roots=allowed_roots, field_name="output_dir"
                    )
                    if raw_out
                    else ""
                )
                raw_settings = (
                    body.get("settings")
                    if isinstance(body.get("settings"), dict)
                    else None
                )
                if raw_settings is not None:
                    raw_settings = _sanitize_prefs_patch(
                        {"settings": raw_settings}, allowed_roots=allowed_roots
                    )["settings"]
                settings = state.merged_settings(raw_settings)
                with state.admission_lock():
                    if state.downloads.is_running() or state.is_model_op_active():
                        self._send_json(
                            409,
                            {
                                "error": (
                                    "Wait for active model download, import, or removal "
                                    "to finish before generating."
                                )
                            },
                        )
                        return True
                    snap = state.jobs.start_job(
                        audio_path=audio_path,
                        output_dir=output_dir,
                        settings=settings,
                        title=body.get("title"),
                        artist=body.get("artist"),
                        subtitle=body.get("subtitle"),
                        pack_name=body.get("pack_name"),
                        turnstile_token=str(body.get("turnstile_token") or "").strip(),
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
                chart = state.get_chart(urllib.parse.unquote(m.group(1)))
                if chart is None:
                    self._send_json(404, {"error": "Chart not found."})
                    return True

                def _opt_img_path(field: str) -> str | None:
                    raw_val = body.get(field)
                    if isinstance(raw_val, str) and raw_val.strip():
                        return _validate_local_path(
                            raw_val, allowed_roots=allowed_roots, field_name=field
                        )
                    return None

                updated = desktop_sm.apply_quick_polish(
                    chart,
                    offset_delta_ms=body.get("offset_delta_ms"),
                    offset_sec=body.get("offset_sec"),
                    title=body.get("title"),
                    artist=body.get("artist"),
                    subtitle=body.get("subtitle"),
                    genre=body.get("genre"),
                    sample_start_sec=body.get("sample_start_sec"),
                    sample_length_sec=body.get("sample_length_sec"),
                    cover_image_path=_opt_img_path("cover_image_path"),
                    clear_cover=bool(body.get("clear_cover", False)),
                    banner_image_path=_opt_img_path("banner_image_path"),
                    clear_banner=bool(body.get("clear_banner", False)),
                    bg_image_path=_opt_img_path("bg_image_path"),
                    clear_bg=bool(body.get("clear_bg", False)),
                    register_media=state.media.media_url,
                )
                hydrated = state.hydrate_chart(updated)
                state.update_chart_record(hydrated)
                desktop_logs.log_event(
                    state.logs, f"Updated chart polish: {hydrated.get('title', '')}"
                )
                self._send_json(200, hydrated)
                return True
            if path == "/api/logs/clear":
                state.logs.clear()
                self._send_json(200, {"ok": True})
                return True
            if m := re.fullmatch(r"/api/charts/([^/]+)/save", path):
                raw_out = str(body.get("output_dir") or "").strip()
                if not raw_out:
                    raise ValueError("Please choose an output folder.")
                output_dir = _validate_local_path(
                    raw_out, allowed_roots=allowed_roots, field_name="output_dir"
                )
                export_folder = (
                    bool(body["export_song_folder"])
                    if "export_song_folder" in body
                    and body["export_song_folder"] is not None
                    else None
                )
                saved = state.save_chart(
                    urllib.parse.unquote(m.group(1)),
                    output_dir,
                    export_song_folder=export_folder,
                )
                if saved is None:
                    self._send_json(404, {"error": "Chart not found."})
                    return True
                desktop_logs.log_event(
                    state.logs,
                    f"Saved chart: {saved.get('title', '')} -> "
                    f"{saved.get('sm_path', output_dir)}",
                )
                self._send_json(200, saved)
                return True
            if m := re.fullmatch(r"/api/charts/([^/]+)/open", path):
                chart_id = urllib.parse.unquote(m.group(1))
                chart = state.get_chart(chart_id)
                if chart is None:
                    self._send_json(404, {"error": "Chart not found."})
                    return True
                if not desktop_state.RecentChartsStore.entry_exists_on_disk(chart):
                    state.discard_chart(chart_id)
                    self._send_json(
                        404,
                        {
                            "error": "Chart files were moved or deleted from disk.",
                            "pruned": True,
                        },
                    )
                    return True
                self._send_json(200, {"ok": True, "chart": state.hydrate_chart(chart)})
                return True
            if m := re.fullmatch(r"/api/recent/([^/]+)/remove", path):
                chart_id = urllib.parse.unquote(m.group(1))
                removed = state.remove_recent(chart_id)
                self._send_json(200, {"ok": True, "removed": removed})
                return True
            if path == "/api/recent/clear":
                removed_count = state.clear_recent()
                self._send_json(200, {"ok": True, "removed": removed_count})
                return True
            if m := re.fullmatch(r"/api/charts/([^/]+)/export-zip", path):
                chart = state.get_chart(urllib.parse.unquote(m.group(1)))
                if chart is None:
                    self._send_json(404, {"error": "Chart not found."})
                    return True
                raw_dest = str(body.get("dest_path") or "").strip()
                if not raw_dest:
                    raise ValueError("Missing dest_path.")
                dest_path = _validate_local_path(
                    raw_dest, allowed_roots=allowed_roots, field_name="dest_path"
                )
                zipped = desktop_sm.export_chart_zip(chart, dest_path)
                desktop_logs.log_event(state.logs, f"Exported chart ZIP: {zipped}")
                self._send_json(200, {"ok": True, "zip_path": str(zipped)})
                return True
            if path == "/api/media/preview":
                raw_path = str(body.get("path") or "").strip()
                if not raw_path:
                    raise ValueError("Missing path.")
                target = _validate_local_path(
                    raw_path, allowed_roots=allowed_roots, field_name="path"
                )
                img_path = pathlib.Path(target)
                if not img_path.is_file():
                    raise FileNotFoundError(f"Image file not found: {img_path}")
                if img_path.suffix.lower() not in desktop_sm.SUPPORTED_IMAGE_EXTENSIONS:
                    raise ValueError(
                        f"Unsupported image format: {img_path.suffix or '(none)'}"
                    )
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "url": state.media.media_url(img_path),
                        "filename": img_path.name,
                    },
                )
                return True
            if path == "/api/system/reveal":
                raw_target = str(body.get("path") or "").strip()
                if not raw_target:
                    raise ValueError("Missing path.")
                target = _validate_local_path(
                    raw_target, allowed_roots=allowed_roots, field_name="path"
                )
                ok = reveal_in_file_manager(target)
                self._send_json(200, {"ok": ok})
                return True
            if path == "/api/system/open-url":
                raw_url = str(body.get("url") or "").strip()
                if not raw_url:
                    raise ValueError("Missing url.")
                ok = desktop_updates.open_external_update_url(raw_url)
                self._send_json(200, {"ok": ok})
                return True
            if path == "/api/dialogs/pick-file":
                raw_kind = str(body.get("kind") or "audio").strip()
                kind = _DIALOG_KIND_ALLOWLIST.get(raw_kind, "audio")
                raw_title = str(body.get("title") or "").strip()
                title = _DIALOG_TITLE_ALLOWLIST.get(raw_title)
                picked = desktop_dialogs.pick_file(kind, title=title)
                self._send_json(200, {"path": picked})
                return True
            if path == "/api/dialogs/pick-files":
                raw_kind = str(body.get("kind") or "audio").strip()
                kind = _DIALOG_KIND_ALLOWLIST.get(raw_kind, "audio")
                raw_title = str(body.get("title") or "").strip()
                title = _DIALOG_TITLE_ALLOWLIST.get(raw_title)
                picked_list = desktop_dialogs.pick_files(kind, title=title)
                self._send_json(200, {"paths": picked_list})
                return True
            if path == "/api/dialogs/pick-folder":
                raw_title = str(body.get("title") or "").strip()
                title = _DIALOG_TITLE_ALLOWLIST.get(raw_title, "Select Output Folder")
                picked = desktop_dialogs.pick_folder(title=title)
                self._send_json(200, {"path": picked})
                return True
            if path == "/api/dialogs/save-zip":
                picked = desktop_dialogs.save_zip(default_name="chart.zip")
                self._send_json(200, {"path": picked})
                return True
            return False

        def _handle_post_queue(
            self,
            path: str,
            body: dict[str, typing.Any],
            state: desktop_state.DesktopState,
        ) -> bool:
            allowed_roots = _allowed_local_roots(state)
            if path == "/api/queue/add":
                raw_paths = body.get("paths")
                if not isinstance(raw_paths, list):
                    raise ValueError("paths must be a list of strings.")
                clean_paths = [
                    _validate_local_path(
                        str(p), allowed_roots=allowed_roots, field_name="paths"
                    )
                    for p in raw_paths
                    if str(p or "").strip()
                ]
                raw_out = body.get("output_dir")
                clean_out = (
                    _validate_local_path(
                        str(raw_out),
                        allowed_roots=allowed_roots,
                        field_name="output_dir",
                    )
                    if isinstance(raw_out, str) and raw_out.strip()
                    else None
                )
                snap = state.queue.add_paths(
                    clean_paths,
                    pack_name=body.get("pack_name"),
                    output_dir=clean_out,
                )
                self._send_json(200, snap)
                return True
            if path == "/api/queue/start":
                raw_settings = (
                    body.get("settings")
                    if isinstance(body.get("settings"), dict)
                    else None
                )
                if raw_settings is not None:
                    raw_settings = _sanitize_prefs_patch(
                        {"settings": raw_settings}, allowed_roots=allowed_roots
                    )["settings"]
                settings = state.merged_settings(raw_settings)
                raw_out = body.get("output_dir")
                clean_out = (
                    _validate_local_path(
                        str(raw_out),
                        allowed_roots=allowed_roots,
                        field_name="output_dir",
                    )
                    if isinstance(raw_out, str) and raw_out.strip()
                    else None
                )
                with state.admission_lock():
                    if state.downloads.is_running() or state.is_model_op_active():
                        self._send_json(
                            409,
                            {
                                "error": (
                                    "Wait for active model download, import, or removal "
                                    "to finish before starting the queue."
                                )
                            },
                        )
                        return True
                    snap = state.queue.start(
                        settings=settings,
                        pack_name=body.get("pack_name"),
                        output_dir=clean_out,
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
                preset = _validate_preset_name(body.get("preset"))
                with state.admission_lock():
                    op_token = state.try_acquire_model_op("download")
                    if op_token is None:
                        self._send_json(
                            409,
                            {
                                "error": (
                                    "Another model download, import, or removal "
                                    "is already in progress."
                                )
                            },
                        )
                        return True
                    if (
                        state.jobs.is_running()
                        or state.queue.is_running()
                        or state.downloads.is_running()
                        or not state.try_acquire_exec_lock()
                    ):
                        state.release_model_op(op_token)
                        self._send_json(
                            409,
                            {
                                "error": (
                                    "Wait for active generation or model download "
                                    "to finish before downloading models."
                                )
                            },
                        )
                        return True

                def _release_download_locks(_tok: str = op_token) -> None:
                    try:
                        state.release_exec_lock()
                    finally:
                        state.release_model_op(_tok)

                try:
                    snap = state.downloads.start(
                        preset,
                        on_finish=_release_download_locks,
                    )
                except Exception:
                    _release_download_locks()
                    raise
                self._send_json(
                    202,
                    {"download_id": snap["download_id"], "status": snap["status"]},
                )
                return True
            if path == "/api/models/acceleration":
                raw_backend = str(body.get("backend") or "").strip().lower()
                raw_dl_preset = str(body.get("download_preset") or "").strip().lower()
                dl_preset = (
                    raw_dl_preset if raw_dl_preset in {"fast", "champion"} else ""
                )
                with state.admission_lock():
                    if (
                        state.jobs.is_running()
                        or state.queue.is_running()
                        or state.downloads.is_running()
                    ):
                        self._send_json(
                            409,
                            {
                                "error": (
                                    "Wait for the active chart generation or download "
                                    "to finish before updating the local AI engine."
                                )
                            },
                        )
                        return True
                    op_token = state.try_acquire_model_op("accel")
                    if op_token is None:
                        self._send_json(
                            409,
                            {
                                "error": (
                                    "Wait for the active model operation to finish "
                                    "before updating the local AI engine."
                                )
                            },
                        )
                        return True

                released = False

                def _release_accel_op() -> None:
                    nonlocal released
                    if not released:
                        released = True
                        state.release_model_op(op_token)

                def _on_accel_finish(final_snap: dict[str, typing.Any]) -> None:
                    try:
                        if final_snap.get(
                            "status"
                        ) == "done" and raw_backend.startswith("offline_"):
                            patch_settings: dict[str, typing.Any] = {
                                "run_mode": "offline"
                            }
                            if dl_preset:
                                patch_settings["preset"] = dl_preset
                            patch: dict[str, typing.Any] = {"settings": patch_settings}
                            if dl_preset and bool(final_snap.get("restart_required")):
                                patch["pending_offline_preset"] = dl_preset
                            state.update_prefs(patch)
                    finally:
                        _release_accel_op()

                try:
                    snap = state.accel.start(raw_backend, on_finish=_on_accel_finish)
                except Exception:
                    _release_accel_op()
                    raise
                if snap.get("relaunching"):
                    try:
                        if raw_backend.startswith("offline_"):
                            relaunch_settings: dict[str, typing.Any] = {
                                "run_mode": "offline"
                            }
                            relaunch_patch: dict[str, typing.Any] = {
                                "settings": relaunch_settings
                            }
                            if dl_preset:
                                relaunch_patch["pending_offline_preset"] = dl_preset
                                relaunch_settings["preset"] = dl_preset
                            state.update_prefs(relaunch_patch)
                    finally:
                        _release_accel_op()
                elif snap.get("status") != "running":
                    _release_accel_op()
                self._send_json(202, snap)
                return True
            if path == "/api/models/import":
                raw_folder = str(body.get("folder_path") or "").strip()
                if not raw_folder:
                    raise ValueError("Missing folder_path.")
                folder = _validate_local_path(
                    raw_folder,
                    allowed_roots=_allowed_local_roots(state),
                    field_name="folder_path",
                )
                with state.admission_lock():
                    op_token = state.try_acquire_model_op("import")
                    if op_token is None:
                        self._send_json(
                            409,
                            {
                                "error": (
                                    "Wait for active model download or removal "
                                    "to finish before importing models."
                                )
                            },
                        )
                        return True
                    if (
                        state.jobs.is_running()
                        or state.queue.is_running()
                        or state.downloads.is_running()
                        or not state.try_acquire_exec_lock()
                    ):
                        state.release_model_op(op_token)
                        self._send_json(
                            409,
                            {
                                "error": (
                                    "Wait for active generation or model download "
                                    "to finish before importing models."
                                )
                            },
                        )
                        return True
                try:
                    try:
                        imported = desktop_models.import_local_models_folder(
                            folder, app_root=state.app_root
                        )
                    finally:
                        state.release_exec_lock()
                finally:
                    state.release_model_op(op_token)
                overview = desktop_models.get_models_overview(
                    state.session_cache,
                    app_root=state.app_root,
                    force_cpu=bool(state.prefs.settings.force_cpu),
                )
                desktop_logs.log_event(
                    state.logs, f"Imported {len(imported)} model file(s) from {folder}"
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
                desktop_logs.log_event(state.logs, "Unloaded warm models from memory")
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
                removed = desktop_models.clear_desktop_cache(cache_dir=state.cache_dir)
                recent_charts, pruned_ids = state.prune_missing_charts()
                desktop_logs.log_event(
                    state.logs, f"Cleared desktop cache ({removed} file(s) removed)"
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
                        "removed_files": removed,
                        "models": overview,
                        "recent_charts": recent_charts,
                        "pruned_chart_ids": pruned_ids,
                    },
                )
                return True
            if path == "/api/models/remove":
                raw_preset = str(body.get("preset") or "").strip().lower()
                if raw_preset not in {"fast", "champion", "encoders", "all"}:
                    raise ValueError(
                        "Invalid model removal target; expected 'fast', "
                        "'champion', 'encoders', or 'all'."
                    )
                with state.admission_lock():
                    op_token = state.try_acquire_model_op("remove")
                    if op_token is None:
                        self._send_json(
                            409,
                            {
                                "error": (
                                    "Wait for active model download, import, or removal "
                                    "to finish before removing models."
                                )
                            },
                        )
                        return True
                    if (
                        state.jobs.is_running()
                        or state.queue.is_running()
                        or state.downloads.is_running()
                        or not state.try_acquire_exec_lock()
                    ):
                        state.release_model_op(op_token)
                        self._send_json(
                            409,
                            {
                                "error": (
                                    "Wait for active generation or model download "
                                    "to finish before removing models."
                                )
                            },
                        )
                        return True
                try:
                    try:
                        removed_files, freed_bytes = (
                            desktop_models.remove_installed_models(
                                raw_preset,
                                session_cache=state.session_cache,
                                app_root=state.app_root,
                            )
                        )
                    finally:
                        state.release_exec_lock()
                finally:
                    state.release_model_op(op_token)
                overview = desktop_models.get_models_overview(
                    state.session_cache,
                    app_root=state.app_root,
                    force_cpu=bool(state.prefs.settings.force_cpu),
                )
                desktop_logs.log_event(
                    state.logs,
                    f"Removed installed models ({raw_preset}): {removed_files} file(s), "
                    f"{freed_bytes / (1024 * 1024):.1f} MB freed",
                )
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "removed_files": removed_files,
                        "freed_bytes": freed_bytes,
                        "models": overview,
                    },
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
        self._prune_thread: threading.Thread | None = None
        self._log_capture: desktop_logs.ConsoleCaptureHandle | None = None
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
        self._log_capture = desktop_logs.install_console_capture(self.state.logs)
        run_mode = str(self.state.prefs.settings.run_mode or "offline")
        engine_label = (
            "installed"
            if desktop_accel.is_offline_engine_installed()
            else "online-only"
        )
        self.state.logs.append(
            f"StepCOVNet Studio ready at {self.url} "
            f"(mode={run_mode}, engine={engine_label}, app_root={self.state.app_root})",
            stream="system",
            level="info",
        )
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
        )
        self._thread.start()
        if desktop_updates.is_portable_or_bundled_root(self.state.app_root):
            self._prune_thread = threading.Thread(
                target=self._prune_superseded_on_startup,
                daemon=True,
            )
            self._prune_thread.start()
        return self

    def _prune_superseded_on_startup(self) -> None:
        """Best-effort non-blocking cleanup of superseded release checkpoints."""
        with self.state.admission_lock():
            op_token = self.state.try_acquire_model_op("prune")
            if op_token is None:
                return
            if (
                self.state.jobs.is_running()
                or self.state.queue.is_running()
                or self.state.downloads.is_running()
                or not self.state.try_acquire_exec_lock()
            ):
                self.state.release_model_op(op_token)
                return
        try:
            try:
                desktop_updates.prune_superseded_release_checkpoints(
                    self.state.app_root,
                    custom_paths=self.state.custom_model_paths(),
                    only_if_portable=True,
                )
            finally:
                self.state.release_exec_lock()
        except Exception:  # noqa: BLE001
            pass
        finally:
            self.state.release_model_op(op_token)

    def stop(self) -> None:
        """Signal SSE streams to close and shut down the HTTP server cleanly."""
        self.stop_event.set()
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self._prune_thread is not None:
            self._prune_thread.join(timeout=2.0)
            self._prune_thread = None
        if self._log_capture is not None:
            self._log_capture.uninstall()
            self._log_capture = None


__all__ = [
    "DEFAULT_UI_DIST_DIR",
    "DesktopApiServer",
    "TOKEN_HEADER",
    "reveal_in_file_manager",
]
