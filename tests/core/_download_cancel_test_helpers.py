from __future__ import annotations

import collections.abc
import contextlib
import http.server
import importlib
import importlib.util
import socket
import ssl
import sys
import threading
import types
import typing
import urllib.parse


def _tls12_client_context() -> ssl.SSLContext:
    """Return a default client ``SSLContext`` explicitly enforcing TLS 1.2+."""
    ctx = ssl.create_default_context()
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return ctx


@contextlib.contextmanager
def _override_sys_module(
    name: str, mod: object | None
) -> collections.abc.Iterator[None]:
    """Temporarily replace or remove a single non-torch ``sys.modules`` entry."""
    sentinel = object()
    prev = sys.modules.get(name, sentinel)
    if mod is None:
        sys.modules.pop(name, None)
    else:
        sys.modules[name] = mod  # type: ignore[assignment]
    try:
        yield
    finally:
        if prev is sentinel:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = prev  # type: ignore[assignment]


def _make_socket_http_modules() -> tuple[
    types.SimpleNamespace, types.SimpleNamespace, types.SimpleNamespace
]:
    """Build socket-backed minimal ``httpx`` / ``httpcore`` modules for CI parity."""

    class _NetworkError(OSError):
        pass

    class _TimeoutError(OSError):
        pass

    class _ConnectError(_NetworkError):
        pass

    class _SyncStream:
        def __init__(self, sock: socket.socket) -> None:
            self._sock = sock

        def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
            if timeout is not None:
                self._sock.settimeout(timeout)
            try:
                return self._sock.recv(max_bytes)
            except TimeoutError as exc:
                raise _TimeoutError(str(exc)) from exc

        def start_tls(
            self,
            ssl_context: ssl.SSLContext,
            server_hostname: str | None = None,
            timeout: float | None = None,
        ) -> _SyncStream:
            if timeout is not None:
                self._sock.settimeout(timeout)
            try:
                wrapped = ssl_context.wrap_socket(
                    self._sock, server_hostname=server_hostname
                )
            except TimeoutError as exc:
                raise _TimeoutError(str(exc)) from exc
            return _SyncStream(wrapped)

    class _Response:
        def __init__(
            self,
            stream: _SyncStream,
            *,
            url: str,
            status_code: int,
            headers: dict[str, str],
            initial_body: bytes,
            content_length: int | None,
            keep_alive: bool,
        ) -> None:
            self.stream = stream
            self.url = url
            self.status_code = status_code
            self.headers = headers
            self.history: list[object] = []
            self._initial_body = initial_body
            self._content_length = content_length
            self._keep_alive = keep_alive
            self._cached_content: bytes | None = None

        def iter_bytes(
            self, chunk_size: int | None = None
        ) -> collections.abc.Iterator[bytes]:
            read_sz = int(chunk_size) if chunk_size and chunk_size > 0 else 16384
            remaining = self._content_length
            initial = self._initial_body
            self._initial_body = b""
            if initial:
                data = initial
                if remaining is not None:
                    data = data[:remaining]
                    remaining -= len(data)
                yield data
            while remaining is None or remaining > 0:
                want = read_sz if remaining is None else min(read_sz, remaining)
                chunk = self.stream.read(want)
                if not chunk:
                    break
                if remaining is not None:
                    remaining -= len(chunk)
                yield chunk

        @property
        def content(self) -> bytes:
            if self._cached_content is None:
                self._cached_content = b"".join(self.iter_bytes())
            return self._cached_content

        def close(self) -> None:
            if not self._keep_alive:
                with contextlib.suppress(OSError):
                    self.stream._sock.close()

        def __enter__(self) -> _Response:
            return self

        def __exit__(self, *_exc: object) -> None:
            self.close()

    class _Client:
        def __init__(self, timeout: float = 10.0) -> None:
            self._timeout = timeout
            self._pooled_stream: _SyncStream | None = None

        def send(self, url: str) -> _Response:
            parsed = urllib.parse.urlparse(url)
            host = parsed.hostname or "127.0.0.1"
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            path = parsed.path or "/"
            stream = self._pooled_stream
            keep_alive = False
            if stream is None:
                try:
                    sock = socket.create_connection((host, port), timeout=self._timeout)
                except OSError as exc:
                    raise _ConnectError(str(exc)) from exc
                stream = _SyncStream(sock)
            try:
                if self._pooled_stream is None and parsed.scheme == "https":
                    stream = stream.start_tls(
                        _tls12_client_context(),
                        server_hostname=host,
                        timeout=self._timeout,
                    )
                req_bytes = (
                    f"GET {path} HTTP/1.1\r\n"
                    f"Host: {host}:{port}\r\n"
                    f"Connection: keep-alive\r\n\r\n"
                ).encode("ascii")
                stream._sock.sendall(req_bytes)
                buf = b""
                while b"\r\n\r\n" not in buf:
                    chunk = stream.read(4096, timeout=self._timeout)
                    if not chunk:
                        raise _NetworkError("connection closed before headers")
                    buf += chunk
                head_raw, _, body_start = buf.partition(b"\r\n\r\n")
                lines = head_raw.decode("latin-1").split("\r\n")
                status_code = int(lines[0].split()[1])
                headers: dict[str, str] = {}
                for line in lines[1:]:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        headers[k.strip()] = v.strip()
            except BaseException:
                if self._pooled_stream is stream:
                    self._pooled_stream = None
                with contextlib.suppress(OSError):
                    stream._sock.close()
                raise
            raw_cl = headers.get("Content-Length", "").strip()
            cl = int(raw_cl) if raw_cl.isascii() and raw_cl.isdigit() else None
            if (
                lines[0].startswith("HTTP/1.1")
                and headers.get("Connection", "").lower() != "close"
                and cl is not None
            ):
                self._pooled_stream = stream
                keep_alive = True
            return _Response(
                stream,
                url=url,
                status_code=status_code,
                headers=headers,
                initial_body=body_start,
                content_length=cl,
                keep_alive=keep_alive,
            )

        def get(self, url: str) -> _Response:
            resp = self.send(url)
            try:
                _ = resp.content
            except BaseException:
                resp.close()
                raise
            return resp

        def stream(self, _method: str, url: str) -> _Response:
            return self.send(url)

        def close(self) -> None:
            if self._pooled_stream is not None:
                with contextlib.suppress(OSError):
                    self._pooled_stream._sock.close()
                self._pooled_stream = None

        def __enter__(self) -> _Client:
            return self

        def __exit__(self, *_exc: object) -> None:
            self.close()

    httpcore_sync_mod = types.SimpleNamespace(SyncStream=_SyncStream)
    httpcore_mod = types.SimpleNamespace(
        NetworkError=_NetworkError,
        TimeoutException=_TimeoutError,
        _backends=types.SimpleNamespace(sync=httpcore_sync_mod),
    )
    httpx_mod = types.SimpleNamespace(
        Client=_Client,
        Response=_Response,
        ConnectError=_ConnectError,
    )
    return httpx_mod, httpcore_mod, httpcore_sync_mod


@contextlib.contextmanager
def _http_client_modules(
    *, force_stub: bool = False
) -> collections.abc.Iterator[tuple[typing.Any, typing.Any, typing.Any]]:
    """Yield ``(httpx, httpcore, httpcore_sync)`` via real packages or socket stubs."""
    has_real = False
    if not force_stub:
        try:
            has_real = (
                importlib.util.find_spec("httpx") is not None
                and importlib.util.find_spec("httpcore._backends.sync") is not None
            )
        except (ImportError, ValueError):
            has_real = False
    if has_real:
        yield (
            importlib.import_module("httpx"),
            importlib.import_module("httpcore"),
            importlib.import_module("httpcore._backends.sync"),
        )
        return
    fake_httpx, fake_httpcore, fake_sync = _make_socket_http_modules()
    with (
        _override_sys_module("httpx", fake_httpx),
        _override_sys_module("httpcore", fake_httpcore),
        _override_sys_module("httpcore._backends", fake_httpcore._backends),
        _override_sys_module("httpcore._backends.sync", fake_sync),
    ):
        yield (fake_httpx, fake_httpcore, fake_sync)


def _start_stalled_http_server(
    *,
    initial_chunk: bytes = b"hello-model",
    total_len: int = 2_000_000,
    content_disposition: str | None = None,
    content_range: str | None = None,
    stall_before_headers: bool = False,
) -> tuple[http.server.ThreadingHTTPServer, str, threading.Event, threading.Event]:
    request_arrived = threading.Event()
    release_gate = threading.Event()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            request_arrived.set()
            if stall_before_headers:
                release_gate.wait(timeout=10.0)
                return
            status = 206 if content_range else 200
            self.send_response(status)
            self.send_header("Content-Length", str(total_len))
            if content_disposition:
                self.send_header("Content-Disposition", content_disposition)
            if content_range:
                self.send_header("Content-Range", content_range)
            self.end_headers()
            try:
                if initial_chunk:
                    self.wfile.write(initial_chunk)
                    self.wfile.flush()
                release_gate.wait(timeout=10.0)
            except OSError:
                return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    threading.Thread(
        target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    return srv, f"http://127.0.0.1:{port}", request_arrived, release_gate
