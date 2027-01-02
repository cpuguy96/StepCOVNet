"""Localhost HTTP + SSE API server for StepCOVNet Desktop Studio."""

from __future__ import annotations

import hmac
import http.server
import json
import pathlib
import queue
import re
import secrets
import threading
import typing
import urllib.parse

from stepcovnet.desktop import accel as desktop_accel
from stepcovnet.desktop import (
    api_routes_core,
    api_routes_models,
    api_security,
    api_static,
)
from stepcovnet.desktop import dialogs as desktop_dialogs
from stepcovnet.desktop import logs as desktop_logs
from stepcovnet.desktop import models as desktop_models
from stepcovnet.desktop import state as desktop_state
from stepcovnet.desktop import updates as desktop_updates

TOKEN_HEADER = "X-StepCOVNet-Token"
DEFAULT_UI_DIST_DIR = pathlib.Path(__file__).resolve().parent / "ui_dist"
SSE_HEARTBEAT_SEC = 1.0

reveal_in_file_manager = api_security.reveal_in_file_manager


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
        self.static_cache_lock = threading.Lock()
        self.static_cache: dict[pathlib.Path, tuple[int, int, bytes, str]] = {}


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
                self.wfile.write(api_security.format_sse(event_name, payload))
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
            api_static.serve_static(self, rel_path, send_json=self._send_json)

        def _serve_media(self, media_id: str) -> None:
            api_static.serve_media(self, media_id, send_json=self._send_json)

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
                if api_routes_core.handle_post_core(
                    path,
                    body,
                    state,
                    send_json=self._send_json,
                    reveal_fn=reveal_in_file_manager,
                ):
                    return
                if api_routes_core.handle_post_queue(
                    path, body, state, send_json=self._send_json
                ):
                    return
                if api_routes_models.handle_post_models(
                    path, body, state, send_json=self._send_json
                ):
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
