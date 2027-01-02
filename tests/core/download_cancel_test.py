from __future__ import annotations

import collections.abc
import contextlib
import http.server
import importlib
import importlib.util
import io
import pathlib
import socket
import ssl
import sys
import tempfile
import threading
import time
import types
import typing
import unittest
import urllib.error
import urllib.parse
import urllib.request
from unittest import mock

import requests
import torch.hub

from stepcovnet.core import (
    download_cancel,
    download_cancel_scope,
    download_cancel_socket,
)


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
    """Build real-socket-backed minimal ``httpx`` / ``httpcore`` modules for CI parity."""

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
    """Yield ``(httpx, httpcore, httpcore_sync)`` using real packages or socket stubs."""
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


class DownloadCancelHelpersTest(unittest.TestCase):
    def test_infer_download_label_and_content_disposition_variants(self) -> None:
        self.assertEqual(
            download_cancel.infer_download_label(
                ["https://cloud.cp.jku.at/dav/final0.ckpt"]
            ),
            "Beat This!",
        )
        self.assertEqual(
            download_cancel.infer_download_label(
                ["https://download.pytorch.org/torchaudio/models/hdemucs_high.pt"]
            ),
            "HDemucs",
        )
        self.assertEqual(
            download_cancel.infer_download_label(
                ["https://huggingface.co/m-a-p/MERT-v1-330M/resolve/main/model.bin"]
            ),
            "MERT",
        )
        self.assertEqual(
            download_cancel.infer_download_label(
                ["https://huggingface.co/OpenMuQ/MuQ-large-msd-iter/resolve/main/a.bin"]
            ),
            "MuQ",
        )
        self.assertEqual(
            download_cancel.infer_download_label(
                ["https://huggingface.co/mtg-upf/omar-rq-multifeature/resolve/main/a"]
            ),
            "OMAR-RQ",
        )
        self.assertEqual(
            download_cancel.infer_download_label(
                ["https://cdn.example/blob123"],
                content_disposition='attachment; filename="weights.pt"',
            ),
            "weights.pt",
        )
        self.assertEqual(
            download_cancel.infer_download_label(
                ["https://cdn.example/blob123"],
                content_disposition="attachment; filename*=UTF-8''my%20model.ckpt",
            ),
            "my model.ckpt",
        )
        self.assertEqual(
            download_cancel.infer_download_label(
                ["https://cdn.example/dir/custom_model.safetensors"]
            ),
            "custom_model.safetensors",
        )
        self.assertEqual(
            download_cancel.infer_download_label(
                ["https://cdn.example/"], fallback="fb"
            ),
            "fb",
        )

    def test_extract_socket_and_tracker_pre_cancelled_behavior(self) -> None:
        s1, s2 = socket.socketpair()
        try:
            wrapped = types.SimpleNamespace(
                stream=types.SimpleNamespace(inner=types.SimpleNamespace(_sock=s1))
            )
            self.assertIs(download_cancel.extract_socket(wrapped), s1)
            # Cycle guard returns None cleanly when no socket exists.
            cyc = types.SimpleNamespace(label="no-sock")
            cyc.self_ref = cyc
            self.assertIsNone(download_cancel.extract_socket(cyc))
            download_cancel.abort_socket(None)

            ev = threading.Event()
            ev.set()
            cb_called: list[bool] = []
            with download_cancel.CancelSocketTracker(ev) as tracker:
                with self.assertRaises(download_cancel.DownloadCancelledError):
                    tracker.register_socket(None)
                with self.assertRaises(download_cancel.DownloadCancelledError):
                    tracker.register_socket(s1)
                with self.assertRaises(download_cancel.DownloadCancelledError):
                    tracker.register_abort_callback(lambda: cb_called.append(True))
            self.assertEqual(cb_called, [True])
        finally:
            s1.close()
            s2.close()

    def test_abort_hf_xet_if_active_only_calls_when_session_loaded(self) -> None:
        aborted: list[bool] = []
        fake_mod = types.SimpleNamespace(
            _GLOBAL_XET_HOLDER=types.SimpleNamespace(_session=object()),
            abort_xet_session=lambda: aborted.append(True),
        )
        with _override_sys_module("huggingface_hub.utils._xet", fake_mod):
            download_cancel.abort_hf_xet_if_active()
        self.assertEqual(aborted, [True])

        idle_mod = types.SimpleNamespace(
            _GLOBAL_XET_HOLDER=types.SimpleNamespace(_session=None),
            abort_xet_session=lambda: aborted.append(False),
        )
        with _override_sys_module("huggingface_hub.utils._xet", idle_mod):
            download_cancel.abort_hf_xet_if_active()
        self.assertEqual(aborted, [True])

        no_fn_mod = types.SimpleNamespace(
            _GLOBAL_XET_HOLDER=types.SimpleNamespace(_session=object()),
        )
        with _override_sys_module("huggingface_hub.utils._xet", no_fn_mod):
            download_cancel.abort_hf_xet_if_active()
        self.assertEqual(aborted, [True])

        with _override_sys_module("huggingface_hub.utils._xet", None):
            download_cancel.abort_hf_xet_if_active()
        self.assertEqual(aborted, [True])

        # Non-filename Content-Disposition falls back cleanly to URL basename.
        self.assertEqual(
            download_cancel.infer_download_label(
                ["https://cdn.example/dir/weights.pt"],
                content_disposition="inline; size=100",
            ),
            "weights.pt",
        )


class RealHttpCancellationTest(unittest.TestCase):
    def test_urllib_stalled_stream_aborts_promptly_and_reports_progress(self) -> None:
        srv, base_url, arrived, release = _start_stalled_http_server(
            initial_chunk=b"x" * 1024,
            total_len=2_000_000,
        )
        cancel_ev = threading.Event()
        progress_events: list[tuple[str, int, int | None]] = []

        def _cancel_after_arrival() -> None:
            if arrived.wait(timeout=3.0):
                time.sleep(0.08)
                cancel_ev.set()

        t_cancel = threading.Thread(target=_cancel_after_arrival, daemon=True)
        t_cancel.start()
        t0 = time.monotonic()
        try:
            with (
                download_cancel.cancellable_third_party_downloads(
                    cancel_ev,
                    on_progress=lambda lbl, d, t: progress_events.append((lbl, d, t)),
                ),
                self.assertRaises(download_cancel.DownloadCancelledError),
                urllib.request.urlopen(f"{base_url}/final0.ckpt", timeout=10.0) as resp,
            ):
                first = resp.read(1024)
                self.assertEqual(len(first), 1024)
                # Server stalls here; socket shutdown must abort promptly.
                resp.read(65536)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 2.0)
            self.assertTrue(any(lbl == "Beat This!" for lbl, _, _ in progress_events))
        finally:
            release.set()
            t_cancel.join(timeout=2.0)
            srv.shutdown()
            srv.server_close()

    def test_urllib_stalled_before_headers_aborts_promptly(self) -> None:
        srv, base_url, arrived, release = _start_stalled_http_server(
            stall_before_headers=True
        )
        cancel_ev = threading.Event()

        def _cancel_after_arrival() -> None:
            if arrived.wait(timeout=3.0):
                time.sleep(0.08)
                cancel_ev.set()

        t_cancel = threading.Thread(target=_cancel_after_arrival, daemon=True)
        t_cancel.start()
        t0 = time.monotonic()
        try:
            with (
                download_cancel.cancellable_third_party_downloads(cancel_ev),
                self.assertRaises(download_cancel.DownloadCancelledError),
            ):
                urllib.request.urlopen(f"{base_url}/hdemucs.pt", timeout=10.0)
            self.assertLess(time.monotonic() - t0, 2.0)
        finally:
            release.set()
            t_cancel.join(timeout=2.0)
            srv.shutdown()
            srv.server_close()

    def test_httpx_stalled_stream_aborts_promptly_and_tracks_resume_range(self) -> None:
        srv, base_url, arrived, release = _start_stalled_http_server(
            initial_chunk=b"a" * 2048,
            total_len=1_000_000,
            content_disposition='attachment; filename="pytorch_model.bin"',
            content_range="bytes 500000-1499999/1500000",
        )
        cancel_ev = threading.Event()
        progress_events: list[tuple[str, int, int | None]] = []

        def _cancel_after_arrival() -> None:
            if arrived.wait(timeout=3.0):
                time.sleep(0.08)
                cancel_ev.set()

        t_cancel = threading.Thread(target=_cancel_after_arrival, daemon=True)
        t_cancel.start()
        t0 = time.monotonic()
        try:
            with (
                _http_client_modules() as (httpx_mod, _, _),
                download_cancel.cancellable_third_party_downloads(
                    cancel_ev,
                    on_progress=lambda lbl, d, t: progress_events.append((lbl, d, t)),
                ),
                self.assertRaises(download_cancel.DownloadCancelledError),
                httpx_mod.Client(timeout=10.0) as client,
                client.stream(
                    "GET", f"{base_url}/m-a-p/MERT-v1-330M/pytorch_model.bin"
                ) as resp,
            ):
                for _chunk in resp.iter_bytes(chunk_size=10 * 1024 * 1024):
                    pass
            self.assertLess(time.monotonic() - t0, 2.0)
            self.assertTrue(
                any(
                    lbl == "MERT" and d >= 502048 and t == 1_500_000
                    for lbl, d, t in progress_events
                ),
                f"unexpected progress events: {progress_events!r}",
            )
        finally:
            release.set()
            t_cancel.join(timeout=2.0)
            srv.shutdown()
            srv.server_close()

    def test_requests_stalled_stream_aborts_promptly_and_other_threads_unaffected(
        self,
    ) -> None:
        srv, base_url, arrived, release = _start_stalled_http_server(
            initial_chunk=b"r" * (20 * 1024),
            total_len=2_000_000,
        )
        cancel_ev = threading.Event()
        progress_events: list[tuple[str, int, int | None]] = []

        def _cancel_after_arrival() -> None:
            if arrived.wait(timeout=3.0):
                time.sleep(0.08)
                cancel_ev.set()

        t_cancel = threading.Thread(target=_cancel_after_arrival, daemon=True)
        t_cancel.start()
        t0 = time.monotonic()
        try:
            with (
                download_cancel.cancellable_third_party_downloads(
                    cancel_ev,
                    on_progress=lambda lbl, d, t: progress_events.append((lbl, d, t)),
                ),
                self.assertRaises(download_cancel.DownloadCancelledError),
                requests.get(
                    f"{base_url}/onset.zip", stream=True, timeout=10.0
                ) as resp,
            ):
                for _chunk in resp.iter_content(chunk_size=512 * 1024):
                    pass
            self.assertLess(time.monotonic() - t0, 2.0)
            self.assertTrue(any(lbl == "onset.zip" for lbl, _, _ in progress_events))

            # Pre-cancelled scope rejects new requests immediately before network I/O.
            with (
                download_cancel.cancellable_third_party_downloads(cancel_ev),
                self.assertRaises(download_cancel.DownloadCancelledError),
            ):
                requests.get(f"{base_url}/onset.zip", timeout=5.0)
            with (
                _http_client_modules() as (httpx_mod, _, _),
                download_cancel.cancellable_third_party_downloads(cancel_ev),
                self.assertRaises(download_cancel.DownloadCancelledError),
                httpx_mod.Client(timeout=5.0) as client,
            ):
                client.get(f"{base_url}/onset.zip")
        finally:
            release.set()
            t_cancel.join(timeout=2.0)
            srv.shutdown()
            srv.server_close()

    def test_completed_transfers_and_thread_isolation_work_cleanly(self) -> None:
        payload = b"m" * 32768

        class _FastHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                body = b'{"ok":true}' if self.path.endswith(".json") else payload
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FastHandler)
        port = srv.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        threading.Thread(
            target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        try:
            cancel_ev = threading.Event()
            progress: list[tuple[str, int, int | None]] = []
            other_thread_ok: list[bool] = []
            with (
                _http_client_modules() as (httpx_mod, _, _),
                download_cancel.cancellable_third_party_downloads(
                    cancel_ev,
                    on_progress=lambda lbl, d, t: progress.append((lbl, d, t)),
                ),
            ):
                # Non-model small JSON does not emit noisy download progress.
                with urllib.request.urlopen(
                    f"{base_url}/config.json", timeout=5.0
                ) as r:
                    self.assertEqual(r.read(), b'{"ok":true}')
                self.assertEqual(progress, [])

                # Model binary completes via urllib.read(), read(amt > 16KiB), read(0),
                # readline/iter, httpx, and requests.
                with urllib.request.urlopen(f"{base_url}/model.pt", timeout=5.0) as r:
                    self.assertEqual(r.read(), payload)
                with urllib.request.urlopen(f"{base_url}/model.pt", timeout=5.0) as r:
                    self.assertEqual(r.read(0), b"")
                    self.assertEqual(r.read(len(payload)), payload)
                with urllib.request.urlopen(
                    f"{base_url}/config.json", timeout=5.0
                ) as r:
                    self.assertEqual(b"".join(r), b'{"ok":true}')
                with (
                    httpx_mod.Client(timeout=5.0) as client,
                    client.stream("GET", f"{base_url}/model.pt") as r,
                ):
                    self.assertEqual(b"".join(r.iter_bytes()), payload)
                with requests.get(
                    f"{base_url}/model.pt", stream=True, timeout=5.0
                ) as r:
                    self.assertEqual(b"".join(r.iter_content(chunk_size=8192)), payload)

                # Unscoped sibling thread is unaffected even after cancel_ev is set.
                cancel_ev.set()

                def _other_worker() -> None:
                    with urllib.request.urlopen(
                        f"{base_url}/config.json", timeout=5.0
                    ) as r:
                        ok_u = r.read() == b'{"ok":true}'
                    with (
                        httpx_mod.Client(timeout=5.0) as c,
                        c.stream("GET", f"{base_url}/config.json") as r,
                    ):
                        ok_h = b"".join(r.iter_bytes()) == b'{"ok":true}'
                    with requests.get(
                        f"{base_url}/config.json", stream=True, timeout=5.0
                    ) as r:
                        ok_r = b"".join(r.iter_content(chunk_size=64)) == b'{"ok":true}'
                    other_thread_ok.append(ok_u and ok_h and ok_r)

                t_other = threading.Thread(target=_other_worker, daemon=True)
                t_other.start()
                t_other.join(timeout=5.0)

            self.assertEqual(other_thread_ok, [True])
            self.assertTrue(
                any(lbl == "model.pt" and d == len(payload) for lbl, d, _ in progress)
            )

            # Nested scopes restore outer scope; default-timeout urlopen & __getattr__ work;
            # non-cancelled errors propagate cleanly instead of turning into cancellations.
            outer_ev = threading.Event()
            inner_ev = threading.Event()
            with (
                _http_client_modules() as (httpx_mod, _, _),
                download_cancel.cancellable_third_party_downloads(outer_ev),
                download_cancel.cancellable_third_party_downloads(inner_ev),
            ):
                with urllib.request.urlopen(f"{base_url}/model.pt") as r:
                    self.assertEqual(r.status, 200)
                    self.assertEqual(r.read(), payload)
                with self.assertRaises(urllib.error.URLError):
                    urllib.request.urlopen(
                        "http://127.0.0.1:1/unreachable", timeout=1.0
                    )
                with (
                    self.assertRaises(httpx_mod.ConnectError),
                    httpx_mod.Client(timeout=1.0) as c,
                ):
                    c.get("http://127.0.0.1:1/unreachable")
                with self.assertRaises(requests.RequestException):
                    requests.get("http://127.0.0.1:1/unreachable", timeout=1.0)

            # Re-check xet_get non-cancelled error passthrough + unscoped passthrough
            # (both 1.x signature with tqdm_class and 0.x signature without tqdm_class).
            def _boom_xet(**_kw: object) -> None:
                raise ValueError("xet failed")

            fake_hf_fd = types.SimpleNamespace(xet_get=_boom_xet)
            unscoped_seen: list[bool] = []
            with (
                _override_sys_module("huggingface_hub.file_download", fake_hf_fd),
                download_cancel.cancellable_third_party_downloads(threading.Event()),
            ):
                with self.assertRaises(ValueError):
                    fake_hf_fd.xet_get(
                        incomplete_path=pathlib.Path("/tmp/a.incomplete"),
                        xet_file_data=object(),
                        headers={},
                        expected_size=10,
                        displayed_filename="a.bin",
                    )

                def _call_unscoped_xet() -> None:
                    try:
                        fake_hf_fd.xet_get(
                            incomplete_path=pathlib.Path("/tmp/b.incomplete"),
                            xet_file_data=object(),
                            headers={},
                        )
                    except ValueError:
                        unscoped_seen.append(True)

                t_xet = threading.Thread(target=_call_unscoped_xet, daemon=True)
                t_xet.start()
                t_xet.join(timeout=3.0)
            self.assertEqual(unscoped_seen, [True])

            # huggingface-hub 0.x xet_get has NO tqdm_class parameter; hook must not
            # inject tqdm_class when unsupported (nor when inspect.signature fails).
            v0_calls: list[dict[str, object]] = []

            def _hf0_xet_get(
                *,
                incomplete_path: pathlib.Path,
                xet_file_data: object,
                headers: dict[str, str],
                expected_size: int | None = None,
                displayed_filename: str | None = None,
                _tqdm_bar: object = None,
            ) -> None:
                v0_calls.append(
                    {
                        "incomplete_path": incomplete_path,
                        "xet_file_data": xet_file_data,
                        "headers": headers,
                        "expected_size": expected_size,
                        "displayed_filename": displayed_filename,
                        "_tqdm_bar": _tqdm_bar,
                    }
                )

            fake_hf0_fd = types.SimpleNamespace(xet_get=_hf0_xet_get)
            with (
                _override_sys_module("huggingface_hub.file_download", fake_hf0_fd),
                download_cancel.cancellable_third_party_downloads(threading.Event()),
            ):
                fake_hf0_fd.xet_get(
                    incomplete_path=pathlib.Path("/tmp/v0.incomplete"),
                    xet_file_data=object(),
                    headers={},
                    expected_size=123,
                    displayed_filename="v0.bin",
                )
            self.assertEqual(len(v0_calls), 1)
            self.assertFalse(
                download_cancel_scope.accepts_kwarg(object(), "tqdm_class")
            )
        finally:
            srv.shutdown()
            srv.server_close()

    def test_xet_get_hook_reports_progress_and_aborts_on_cancel(self) -> None:
        cancel_ev = threading.Event()
        progress_events: list[tuple[str, int, int | None]] = []
        xet_aborted: list[bool] = []

        def _fake_xet_get(
            *,
            incomplete_path: pathlib.Path,
            xet_file_data: object,
            headers: dict[str, str],
            expected_size: int | None = None,
            displayed_filename: str | None = None,
            tqdm_class: type | None = None,
            _tqdm_bar: object = None,
        ) -> None:
            del incomplete_path, xet_file_data, headers, displayed_filename, _tqdm_bar
            assert tqdm_class is not None
            bar = tqdm_class(total=expected_size, disable=True)
            bar.update(500_000)
            cancel_ev.set()
            bar.update(500_000)

        class _FakeTqdm:
            def __init__(
                self,
                *,
                total: int | None = None,
                disable: bool = False,
                initial: int = 0,
            ) -> None:
                del disable
                self.total = total
                self.n = initial

            def update(self, n: int | float | None = 1) -> None:
                if n is not None:
                    self.n += int(n)

        fake_hf_fd = types.SimpleNamespace(xet_get=_fake_xet_get)
        fake_hf_utils = types.SimpleNamespace(tqdm=_FakeTqdm)
        fake_xet_mod = types.SimpleNamespace(
            _GLOBAL_XET_HOLDER=types.SimpleNamespace(_session=object()),
            abort_xet_session=lambda: xet_aborted.append(True),
        )
        with (
            _override_sys_module("huggingface_hub.file_download", fake_hf_fd),
            _override_sys_module("huggingface_hub.utils", fake_hf_utils),
            _override_sys_module("huggingface_hub.utils._xet", fake_xet_mod),
            download_cancel.cancellable_third_party_downloads(
                cancel_ev,
                on_progress=lambda lbl, d, t: progress_events.append((lbl, d, t)),
            ),
            self.assertRaises(download_cancel.DownloadCancelledError),
        ):
            fake_hf_fd.xet_get(
                incomplete_path=pathlib.Path(
                    "/tmp/models--OpenMuQ--MuQ-large-msd-iter/blobs/abc.incomplete"
                ),
                xet_file_data=object(),
                headers={},
                expected_size=1_000_000,
                displayed_filename="model.safetensors",
            )
        self.assertTrue(
            any(lbl == "MuQ" and d == 500_000 for lbl, d, _ in progress_events)
        )
        self.assertTrue(len(xet_aborted) >= 1)

    def test_torch_hub_download_url_to_file_aborts_promptly_and_cleans_partial(
        self,
    ) -> None:
        srv, base_url, arrived, release = _start_stalled_http_server(
            initial_chunk=b"b" * 16384,
            total_len=2_000_000,
        )
        cancel_ev = threading.Event()
        progress_events: list[tuple[str, int, int | None]] = []

        def _cancel_after_arrival() -> None:
            if arrived.wait(timeout=3.0):
                time.sleep(0.08)
                cancel_ev.set()

        t_cancel = threading.Thread(target=_cancel_after_arrival, daemon=True)
        t_cancel.start()
        t0 = time.monotonic()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                dst = pathlib.Path(tmp) / "beat_this-final0.ckpt"
                with (
                    download_cancel.cancellable_third_party_downloads(
                        cancel_ev,
                        on_progress=lambda lbl, d, t: progress_events.append(
                            (lbl, d, t)
                        ),
                    ),
                    self.assertRaises(download_cancel.DownloadCancelledError),
                ):
                    torch.hub.download_url_to_file(
                        f"{base_url}/final0.ckpt",
                        str(dst),
                        progress=False,
                    )
                self.assertLess(time.monotonic() - t0, 2.0)
                self.assertFalse(dst.exists())
                self.assertEqual(list(pathlib.Path(tmp).glob("*.partial")), [])
                self.assertTrue(
                    any(lbl == "Beat This!" for lbl, _, _ in progress_events)
                )
        finally:
            release.set()
            t_cancel.join(timeout=2.0)
            srv.shutdown()
            srv.server_close()

    def test_pre_header_stalls_abort_promptly_across_httpx_requests_and_urlopen_context(
        self,
    ) -> None:
        for kind in ("httpx", "requests", "urlopen_ctx"):
            srv, base_url, arrived, release = _start_stalled_http_server(
                stall_before_headers=True
            )
            cancel_ev = threading.Event()

            def _cancel_after_arrival(
                _arr: threading.Event = arrived,
                _ev: threading.Event = cancel_ev,
            ) -> None:
                if _arr.wait(timeout=3.0):
                    time.sleep(0.08)
                    _ev.set()

            t_cancel = threading.Thread(target=_cancel_after_arrival, daemon=True)
            t_cancel.start()
            t0 = time.monotonic()
            try:
                with (
                    _http_client_modules() as (httpx_mod, _, _),
                    download_cancel.cancellable_third_party_downloads(cancel_ev),
                    self.assertRaises(download_cancel.DownloadCancelledError),
                ):
                    if kind == "httpx":
                        with httpx_mod.Client(timeout=10.0) as client:
                            client.get(f"{base_url}/stalled.bin")
                    elif kind == "requests":
                        requests.get(
                            f"{base_url}/stalled.bin", stream=True, timeout=10.0
                        )
                    else:
                        urllib.request.urlopen(
                            f"{base_url}/stalled.bin", timeout=10.0, context=None
                        )
                self.assertLess(
                    time.monotonic() - t0,
                    2.0,
                    f"{kind} pre-header stall did not abort promptly",
                )
            finally:
                release.set()
                t_cancel.join(timeout=2.0)
                srv.shutdown()
                srv.server_close()

    def test_pooled_httpx_client_redirect_guard_xet_keyboard_interrupt_and_rollback(
        self,
    ) -> None:
        # 1. Pooled keep-alive httpx client stalling on 2nd request aborts promptly.
        req_num = {"n": 0}
        second_arrived = threading.Event()
        release_second = threading.Event()

        class _KeepAliveHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                req_num["n"] += 1
                if req_num["n"] == 1:
                    body = b"ok"
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    self.wfile.flush()
                    return
                second_arrived.set()
                release_second.wait(timeout=10.0)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _KeepAliveHandler)
        base_url = f"http://127.0.0.1:{srv.server_address[1]}"
        threading.Thread(
            target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        try:
            with (
                _http_client_modules() as (httpx_mod, _, _),
                httpx_mod.Client(timeout=10.0) as pooled_client,
            ):
                # Warm connection BEFORE entering cancellable_third_party_downloads.
                self.assertEqual(pooled_client.get(f"{base_url}/warm").content, b"ok")
                cancel_ev = threading.Event()

                def _cancel_second() -> None:
                    if second_arrived.wait(timeout=3.0):
                        time.sleep(0.08)
                        cancel_ev.set()

                t_c = threading.Thread(target=_cancel_second, daemon=True)
                t_c.start()
                t0 = time.monotonic()
                with (
                    download_cancel.cancellable_third_party_downloads(cancel_ev),
                    self.assertRaises(download_cancel.DownloadCancelledError),
                ):
                    pooled_client.get(f"{base_url}/stalled")
                t_c.join(timeout=2.0)
                self.assertLess(time.monotonic() - t0, 2.0)
        finally:
            release_second.set()
            srv.shutdown()
            srv.server_close()

        # 2. SafeRedirectHandler blocks https -> http downgrade and ftp redirects.
        handler = download_cancel_socket.SafeRedirectHandler()
        https_req = urllib.request.Request("https://cdn.example/a.pt")
        with self.assertRaises(ValueError):
            handler.redirect_request(
                https_req, None, 302, "Found", {}, "http://downgrade.example/a.pt"
            )
        http_req = urllib.request.Request("http://cdn.example/a.pt")
        with self.assertRaises(ValueError):
            handler.redirect_request(
                http_req, None, 302, "Found", {}, "ftp://bad.example/a.pt"
            )

        # 3. KeyboardInterrupt inside xet_get propagates instead of being swallowed.
        def _raise_ki(**_kw: object) -> None:
            raise KeyboardInterrupt

        fake_ki_fd = types.SimpleNamespace(xet_get=_raise_ki)
        with (
            _override_sys_module("huggingface_hub.file_download", fake_ki_fd),
            download_cancel.cancellable_third_party_downloads(threading.Event()),
            self.assertRaises(KeyboardInterrupt),
        ):
            fake_ki_fd.xet_get(
                incomplete_path=pathlib.Path("/tmp/k.incomplete"),
                xet_file_data=object(),
                headers={},
            )

        # 4. Partial hook-install failure rolls back already-patched globals cleanly.
        orig_urlopen = urllib.request.urlopen
        orig_create_conn = socket.create_connection
        broken_httpx = types.SimpleNamespace(Client=int, Response=int)
        with (
            _override_sys_module("httpx", broken_httpx),
            self.assertRaises(AttributeError),
            download_cancel.cancellable_third_party_downloads(threading.Event()),
        ):
            pass
        self.assertIs(urllib.request.urlopen, orig_urlopen)
        self.assertIs(socket.create_connection, orig_create_conn)
        # Re-entering normally after rollback still works cleanly.
        with download_cancel.cancellable_third_party_downloads(threading.Event()):
            pass
        self.assertIs(urllib.request.urlopen, orig_urlopen)

    def test_tls_handshake_stall_pooled_requests_and_pre_cancelled_xet_session(
        self,
    ) -> None:
        from stepcovnet.desktop import launch as desktop_launch

        # 1. Real TLS handshake stall (TCP accept without ServerHello) aborts < 2s
        #    for BOTH cancellable_third_party_downloads (https://) AND standalone
        #    download_file_verified.
        def _run_tls_stall_case(use_standalone: bool) -> None:
            accepted = threading.Event()
            release = threading.Event()
            held_conns: list[socket.socket] = []

            srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv_sock.bind(("127.0.0.1", 0))
            port = srv_sock.getsockname()[1]
            srv_sock.listen(4)
            srv_sock.settimeout(5.0)

            def _accept_and_stall() -> None:
                try:
                    conn, _ = srv_sock.accept()
                    held_conns.append(conn)
                    accepted.set()
                    release.wait(timeout=10.0)
                except OSError:
                    return

            t_srv = threading.Thread(target=_accept_and_stall, daemon=True)
            t_srv.start()
            cancel_ev = threading.Event()

            def _cancel_after_accept() -> None:
                if accepted.wait(timeout=3.0):
                    time.sleep(0.08)
                    cancel_ev.set()

            t_cancel = threading.Thread(target=_cancel_after_accept, daemon=True)
            t_cancel.start()
            t0 = time.monotonic()
            try:
                if use_standalone:
                    with tempfile.TemporaryDirectory() as tmp:
                        dest = pathlib.Path(tmp) / "weights.pt"
                        with self.assertRaises(download_cancel.DownloadCancelledError):
                            desktop_launch.download_file_verified(
                                f"https://127.0.0.1:{port}/weights.pt",
                                dest,
                                allow_unverified_remote=True,
                                timeout_sec=10.0,
                                cancel_event=cancel_ev,
                            )
                else:
                    with (
                        download_cancel.cancellable_third_party_downloads(cancel_ev),
                        self.assertRaises(download_cancel.DownloadCancelledError),
                    ):
                        urllib.request.urlopen(
                            f"https://127.0.0.1:{port}/weights.pt", timeout=10.0
                        )
                self.assertLess(time.monotonic() - t0, 2.0)
            finally:
                release.set()
                t_cancel.join(timeout=2.0)
                t_srv.join(timeout=2.0)
                for c in held_conns:
                    c.close()
                srv_sock.close()

        _run_tls_stall_case(use_standalone=False)
        _run_tls_stall_case(use_standalone=True)

        # 2. Pooled keep-alive requests.Session stalling on 2nd request aborts < 2s.
        req_num = {"n": 0}
        second_arrived = threading.Event()
        release_second = threading.Event()

        class _RequestsKeepAliveHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                req_num["n"] += 1
                if req_num["n"] == 1:
                    body = b"ok"
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    self.wfile.flush()
                    return
                second_arrived.set()
                release_second.wait(timeout=10.0)

        srv = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), _RequestsKeepAliveHandler
        )
        base_url = f"http://127.0.0.1:{srv.server_address[1]}"
        threading.Thread(
            target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        try:
            with requests.Session() as sess:
                self.assertEqual(
                    sess.get(f"{base_url}/warm", timeout=5.0).content, b"ok"
                )
                cancel_ev = threading.Event()

                def _cancel_second() -> None:
                    if second_arrived.wait(timeout=3.0):
                        time.sleep(0.08)
                        cancel_ev.set()

                t_c = threading.Thread(target=_cancel_second, daemon=True)
                t_c.start()
                t0 = time.monotonic()
                with (
                    download_cancel.cancellable_third_party_downloads(cancel_ev),
                    self.assertRaises(download_cancel.DownloadCancelledError),
                ):
                    sess.get(f"{base_url}/stalled", stream=True, timeout=10.0)
                t_c.join(timeout=2.0)
                self.assertLess(time.monotonic() - t0, 2.0)
        finally:
            release_second.set()
            srv.shutdown()
            srv.server_close()

        # 3. Pre-cancelled scope blocks hf_xet.get_xet_session() before session creation.
        pre_cancel = threading.Event()
        pre_cancel.set()
        fake_pre_xet = types.SimpleNamespace(get_xet_session=lambda: object())
        with (
            _override_sys_module("huggingface_hub.utils._xet", fake_pre_xet),
            download_cancel.cancellable_third_party_downloads(pre_cancel),
            self.assertRaises(download_cancel.DownloadCancelledError),
        ):
            fake_pre_xet.get_xet_session()

    def test_edge_cases_redirects_ssl_optional_modules_and_wrappers(self) -> None:
        # 1. Helper edge cases: valid redirect, __slots__ obj, closed socket,
        #    empty Content-Disposition filename/filename*, Content-Range fallback.
        handler = download_cancel_socket.SafeRedirectHandler()
        ok_req = handler.redirect_request(
            urllib.request.Request("https://cdn.example/a.pt"),
            None,
            302,
            "Found",
            {},
            "https://cdn.example/b.pt",
        )
        self.assertIsNotNone(ok_req)
        self.assertIsNone(download_cancel.extract_socket(object()))
        s1, s2 = socket.socketpair()
        s1.close()
        s2.close()
        download_cancel.abort_socket(s1)

        self.assertEqual(
            download_cancel.infer_download_label(
                ["https://cdn.example/"],
                content_disposition="attachment; filename=\"\"; filename*=UTF-8''",
                fallback="fb",
            ),
            "fb",
        )
        self.assertTrue(
            download_cancel_socket.is_model_download(
                ["https://cdn.example/blob"],
                content_disposition='attachment; filename="weights.pt"',
                total_bytes=10,
            )
        )
        self.assertEqual(
            download_cancel_socket.parse_content_range_offset_and_total(None), (0, None)
        )
        self.assertEqual(
            download_cancel_socket.parse_content_range_offset_and_total(
                {"Content-Range": "bytes invalid", "Content-Length": "42"}
            ),
            (0, 42),
        )

        # 2. CancelSocketTracker prunes dead weakrefs, closed sockets, OSError fileno,
        #    rejects active re-entry, and tolerates exit without enter.
        ev = threading.Event()
        idle_tracker = download_cancel.CancelSocketTracker(ev)
        idle_tracker.__exit__(None, None, None)
        with download_cancel.CancelSocketTracker(ev) as tracker:
            with self.assertRaises(RuntimeError):
                tracker.__enter__()
            s_a, s_b = socket.socketpair()
            s_c, s_d = socket.socketpair()
            try:
                tracker.register_socket(s_a)
                s_a.close()

                class _BadFilenoSock(socket.socket):
                    def fileno(self) -> int:
                        raise OSError("bad fd")

                bad_sock = _BadFilenoSock()
                try:
                    tracker.register_socket(bad_sock)
                finally:
                    socket.socket.close(bad_sock)
                tracker.register_socket(s_c)
            finally:
                s_b.close()
                s_c.close()
                s_d.close()

        # 3. Missing optional modules degrade cleanly when import_module fails.
        with (
            mock.patch.object(
                importlib,
                "import_module",
                side_effect=ImportError("not installed"),
                autospec=True,
            ),
            download_cancel.cancellable_third_party_downloads(threading.Event()),
        ):
            pass

        # 4. build_cancellable_opener pre-cancelled HTTP/HTTPS, HTTP post-connect
        #    cancel, HTTPS proxy tunnel, and fake SSLContext wrap/handshake errors.
        pre_ev = threading.Event()
        pre_ev.set()
        with download_cancel.CancelSocketTracker(pre_ev) as tr_pre:
            opener_pre = download_cancel.build_cancellable_opener(
                download_cancel_socket.SafeRedirectHandler(),
                cancel_event=pre_ev,
                tracker=tr_pre,
            )
            with self.assertRaises(download_cancel.DownloadCancelledError):
                opener_pre.open("http://127.0.0.1:1/a", timeout=1.0)
            with self.assertRaises(download_cancel.DownloadCancelledError):
                opener_pre.open("https://127.0.0.1:1/a", timeout=1.0)

        # Open a real loopback TCP listener for HTTP post-connect & HTTPS fake-SSL tests.
        accepted_socks: list[socket.socket] = []
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        lport = listener.getsockname()[1]
        listener.listen(8)
        listener.settimeout(0.2)
        stop_srv = threading.Event()
        send_proxy_200 = threading.Event()
        tunnel_accepted = threading.Event()

        def _accept_loop() -> None:
            while not stop_srv.is_set():
                try:
                    conn, _ = listener.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                accepted_socks.append(conn)
                tunnel_accepted.set()
                if send_proxy_200.is_set():
                    with contextlib.suppress(OSError):
                        conn.settimeout(1.0)
                        conn.recv(1024)
                        conn.sendall(b"HTTP/1.1 200 Connection Established\r\n\r\n")

        t_acc = threading.Thread(target=_accept_loop, daemon=True)
        t_acc.start()
        try:
            # HTTP connect cancelled right before tracker.register_socket.
            ev_http_post = threading.Event()
            with download_cancel.CancelSocketTracker(ev_http_post) as tr_hp:
                orig_reg = tr_hp.register_socket

                def _reg_cancel(sock: socket.socket | None) -> None:
                    ev_http_post.set()
                    orig_reg(sock)

                tr_hp.register_socket = _reg_cancel  # type: ignore[method-assign]
                op_hp = download_cancel.build_cancellable_opener(
                    download_cancel_socket.SafeRedirectHandler(),
                    cancel_event=ev_http_post,
                    tracker=tr_hp,
                )
                with self.assertRaises(download_cancel.DownloadCancelledError):
                    op_hp.open(f"http://127.0.0.1:{lport}/x", timeout=2.0)

            # HTTPS connect with fake SSLContext exercising wrap error, post-handshake
            # cancel, DownloadCancelledError, plain OSError, clean handshake, and proxy tunnel!
            for mode in (
                "wrap_err",
                "post_hs_cancel",
                "hs_cancel_err",
                "hs_oserr",
                "hs_ok",
            ):
                ev_ssl = threading.Event()

                class _FakeSSLSock:
                    def __init__(
                        self,
                        raw: socket.socket,
                        _mode: str = mode,
                        _ev: threading.Event = ev_ssl,
                    ) -> None:
                        self._raw = raw
                        self._mode = _mode
                        self._ev = _ev

                    def do_handshake(self) -> None:
                        if self._mode == "hs_ok":
                            return
                        if self._mode == "post_hs_cancel":
                            self._ev.set()
                            return
                        if self._mode == "hs_cancel_err":
                            raise download_cancel.DownloadCancelledError("hs cancel")
                        raise OSError("tls failure")

                    def sendall(self, _data: bytes) -> None:
                        raise OSError("post-handshake write stop")

                    def close(self) -> None:
                        self._raw.close()

                class _FakeSSLContext:
                    def __init__(self, _mode: str = mode) -> None:
                        self._mode = _mode

                    def wrap_socket(
                        self,
                        sock: socket.socket,
                        *,
                        server_hostname: str | None = None,
                        do_handshake_on_connect: bool = True,
                    ) -> _FakeSSLSock:
                        del server_hostname, do_handshake_on_connect
                        if self._mode == "wrap_err":
                            raise RuntimeError("wrap failed")
                        return _FakeSSLSock(sock)

                with download_cancel.CancelSocketTracker(ev_ssl) as tr_s:
                    op_s = download_cancel.build_cancellable_opener(
                        download_cancel_socket.SafeRedirectHandler(),
                        cancel_event=ev_ssl,
                        tracker=tr_s,
                        context=_FakeSSLContext(),  # type: ignore[arg-type]
                    )
                    req_s = urllib.request.Request(f"https://127.0.0.1:{lport}/w.pt")
                    if mode == "wrap_err":
                        send_proxy_200.set()
                        req_s.set_proxy(f"127.0.0.1:{lport}", "https")
                        with self.assertRaises(RuntimeError):
                            op_s.open(req_s, timeout=2.0)
                        send_proxy_200.clear()
                    elif mode in {"post_hs_cancel", "hs_cancel_err"}:
                        with self.assertRaises(download_cancel.DownloadCancelledError):
                            op_s.open(req_s, timeout=2.0)
                    else:
                        with self.assertRaises((OSError, urllib.error.URLError)):
                            op_s.open(req_s, timeout=2.0)

            # Cancelled HTTPS proxy tunnel translates OSError into DownloadCancelledError.
            ev_tun = threading.Event()
            tunnel_accepted.clear()

            def _cancel_proxy_tunnel() -> None:
                if tunnel_accepted.wait(timeout=3.0):
                    time.sleep(0.05)
                    ev_tun.set()

            t_tun = threading.Thread(target=_cancel_proxy_tunnel, daemon=True)
            t_tun.start()
            try:
                with download_cancel.CancelSocketTracker(ev_tun) as tr_tun:
                    op_tun = download_cancel.build_cancellable_opener(
                        download_cancel_socket.SafeRedirectHandler(),
                        cancel_event=ev_tun,
                        tracker=tr_tun,
                    )
                    req_tun = urllib.request.Request(
                        f"https://127.0.0.1:{lport}/tun.pt"
                    )
                    req_tun.set_proxy(f"127.0.0.1:{lport}", "https")
                    with self.assertRaises(download_cancel.DownloadCancelledError):
                        op_tun.open(req_tun, timeout=5.0)
            finally:
                t_tun.join(timeout=2.0)

            # 5. _wrapped_ssl_wrap_socket unscoped, non-cancelled OSError, DownloadCancelledError,
            #    and httpcore SyncStream.start_tls!
            with (
                _http_client_modules() as (_, httpcore_mod, httpcore_sync_mod),
                download_cancel.cancellable_third_party_downloads(threading.Event()),
            ):
                # server_side=True takes the passthrough branch.
                s_srv1, s_srv2 = socket.socketpair()
                try:
                    ctx_plain = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                    ctx_plain.minimum_version = ssl.TLSVersion.TLSv1_2
                    srv_ssl = ctx_plain.wrap_socket(
                        s_srv1, server_side=True, do_handshake_on_connect=False
                    )
                    srv_ssl.close()
                finally:
                    s_srv1.close()
                    s_srv2.close()

                # Client wrap_socket non-cancelled OSError propagates cleanly.
                c_sock = socket.create_connection(("127.0.0.1", lport), timeout=2.0)
                c_sock.settimeout(0.1)
                try:
                    with self.assertRaises(OSError):
                        _tls12_client_context().wrap_socket(
                            c_sock, server_hostname="localhost"
                        )
                finally:
                    c_sock.close()

                # httpcore SyncStream.start_tls inside scope registers socket & propagates TLS error.
                c_sock2 = socket.create_connection(("127.0.0.1", lport), timeout=2.0)
                c_sock2.settimeout(0.1)
                try:
                    ss = httpcore_sync_mod.SyncStream(c_sock2)
                    with self.assertRaises(
                        (
                            OSError,
                            httpcore_mod.NetworkError,
                            httpcore_mod.TimeoutException,
                        )
                    ):
                        ss.start_tls(
                            ssl_context=_tls12_client_context(),
                            server_hostname="localhost",
                            timeout=0.1,
                        )
                finally:
                    c_sock2.close()

                # SyncStream.start_tls succeeding inside scope AND outside scope.
                s_tls1, s_tls2 = socket.socketpair()
                try:

                    class _PassThroughSSL:
                        def wrap_socket(
                            self, sock: socket.socket, **_kw: object
                        ) -> socket.socket:
                            return sock

                    ss_ok = httpcore_sync_mod.SyncStream(s_tls1)
                    self.assertIsNotNone(
                        ss_ok.start_tls(
                            ssl_context=_PassThroughSSL(),  # type: ignore[arg-type]
                            server_hostname="localhost",
                        )
                    )
                    unscoped_tls: list[bool] = []

                    def _unscoped_start_tls() -> None:
                        out_stream = httpcore_sync_mod.SyncStream(s_tls2).start_tls(
                            ssl_context=_PassThroughSSL(),  # type: ignore[arg-type]
                            server_hostname="localhost",
                        )
                        unscoped_tls.append(out_stream is not None)

                    t_ut = threading.Thread(target=_unscoped_start_tls, daemon=True)
                    t_ut.start()
                    t_ut.join(timeout=3.0)
                    self.assertEqual(unscoped_tls, [True])
                finally:
                    s_tls1.close()
                    s_tls2.close()

                # _wrapped_ssl_wrap_socket clean handshake, post-handshake cancel,
                # and handshake OSError while cancelled.
                ev_inner = threading.Event()
                with download_cancel.cancellable_third_party_downloads(ev_inner):
                    s_w1, s_w2 = socket.socketpair()
                    try:
                        with mock.patch.object(
                            ssl.SSLSocket,
                            "do_handshake",
                            return_value=None,
                            autospec=True,
                        ):
                            ok_ssl = _tls12_client_context().wrap_socket(
                                s_w1, server_hostname="localhost"
                            )
                            ok_ssl.close()
                    finally:
                        s_w1.close()
                        s_w2.close()

                    s_w3, s_w4 = socket.socketpair()
                    try:

                        def _hs_err_cancelled(_self: ssl.SSLSocket) -> None:
                            ev_inner.set()
                            raise OSError("aborted handshake")

                        with (
                            mock.patch.object(
                                ssl.SSLSocket,
                                "do_handshake",
                                side_effect=_hs_err_cancelled,
                                autospec=True,
                            ),
                            self.assertRaises(download_cancel.DownloadCancelledError),
                        ):
                            _tls12_client_context().wrap_socket(
                                s_w3, server_hostname="localhost"
                            )
                    finally:
                        s_w3.close()
                        s_w4.close()

                    s_w5, s_w6 = socket.socketpair()
                    try:
                        with self.assertRaises(download_cancel.DownloadCancelledError):
                            _tls12_client_context().wrap_socket(
                                s_w5,
                                server_hostname="localhost",
                                do_handshake_on_connect=False,
                            )
                    finally:
                        s_w5.close()
                        s_w6.close()

            # 6. CancellableUrllibResponse read/readline errors & model progress.
            ev_resp = threading.Event()
            prog_resp: list[tuple[str, int, int | None]] = []
            with download_cancel.CancelSocketTracker(ev_resp) as tr_r:
                sc_r = download_cancel_scope.DownloadScope(
                    cancel_event=ev_resp,
                    tracker=tr_r,
                    on_progress=lambda lbl, d, t: prog_resp.append((lbl, d, t)),
                )

                class _FakeRawResp:
                    def __init__(self, *, mode: str) -> None:
                        self.headers = {"Content-Length": "10"}
                        self.url = "https://cdn.example/model.pt"
                        self._mode = mode
                        self._lines = [b"line1\n", b""]

                    def read(self, _n: int = -1) -> bytes:
                        if self._mode == "cancel_err":
                            ev_resp.set()
                            raise OSError("aborted")
                        raise OSError("read boom")

                    def readline(self, _limit: int = -1) -> bytes:
                        if self._mode == "ok_lines":
                            return self._lines.pop(0)
                        if self._mode == "cancel_err":
                            ev_resp.set()
                            raise OSError("aborted line")
                        raise OSError("line boom")

                    def close(self) -> None:
                        return

                r_lines = download_cancel_scope.CancellableUrllibResponse(
                    _FakeRawResp(mode="ok_lines"),
                    sc_r,
                    url="https://cdn.example/model.pt",
                )
                self.assertEqual(r_lines.readline(), b"line1\n")
                self.assertEqual(r_lines.readline(), b"")
                self.assertTrue(prog_resp)

                r_err = download_cancel_scope.CancellableUrllibResponse(
                    _FakeRawResp(mode="err"), sc_r, url="https://cdn.example/model.pt"
                )
                with self.assertRaises(OSError):
                    r_err.read(16)
                with self.assertRaises(OSError):
                    r_err.readline()

                r_cerr = download_cancel_scope.CancellableUrllibResponse(
                    _FakeRawResp(mode="cancel_err"),
                    sc_r,
                    url="https://cdn.example/model.pt",
                )
                with self.assertRaises(download_cancel.DownloadCancelledError):
                    r_cerr.read(16)
                ev_resp.clear()
                with self.assertRaises(download_cancel.DownloadCancelledError):
                    r_cerr.readline()

                # read(amt > 16384) hitting EOF before amt returns accumulated bytes.
                class _ShortResp:
                    headers = {"Content-Length": "5"}
                    url = "https://cdn.example/model.pt"

                    def __init__(self) -> None:
                        self._buf = io.BytesIO(b"hello")

                    def read(self, n: int = -1) -> bytes:
                        return self._buf.read(n)

                    def close(self) -> None:
                        return

                ev_resp.clear()
                r_short = download_cancel_scope.CancellableUrllibResponse(
                    _ShortResp(), sc_r, url="https://cdn.example/model.pt"
                )
                self.assertEqual(r_short.read(32768), b"hello")

            # 7. make_cancellable_create_connection error/cancel paths &
            #    iter_cancellable_response_chunks empty chunk / non-model / error paths.
            ev_cc = threading.Event()
            with download_cancel.cancellable_third_party_downloads(ev_cc):
                # create_connection raising while cancelled -> DownloadCancelledError.

                def _fail_after_cancel(*_a: object, **_kw: object) -> socket.socket:
                    ev_cc.set()
                    raise OSError("connect aborted")

                wrapped_cc_err = (
                    download_cancel_scope.make_cancellable_create_connection(
                        _fail_after_cancel, get_scope=download_cancel._current_scope
                    )
                )
                with self.assertRaises(download_cancel.DownloadCancelledError):
                    wrapped_cc_err(("127.0.0.1", 1))
                ev_cc.clear()

                # create_connection succeeding right as cancel fires -> closes sock & raises.
                def _conn_then_cancel(*_a: object, **_kw: object) -> socket.socket:
                    s_tmp1, s_tmp2 = socket.socketpair()
                    s_tmp2.close()
                    ev_cc.set()
                    return s_tmp1

                wrapped_cc_post = (
                    download_cancel_scope.make_cancellable_create_connection(
                        _conn_then_cancel, get_scope=download_cancel._current_scope
                    )
                )
                with self.assertRaises(download_cancel.DownloadCancelledError):
                    wrapped_cc_post(("127.0.0.1", 1))
                ev_cc.clear()

                # iter_cancellable_response_chunks: empty chunk, non-model,
                # DownloadCancelledError, and non-cancelled OSError.
                scope_cur = download_cancel._current_scope()
                assert scope_cur is not None
                fake_http_resp = types.SimpleNamespace(
                    history=[], url="https://cdn.example/config.json", headers={}
                )
                chunks_out = list(
                    download_cancel_scope.iter_cancellable_response_chunks(
                        fake_http_resp,
                        scope_cur,
                        stream_attr="raw",
                        chunk_iter=iter([b"", b"ok"]),
                    )
                )
                self.assertEqual(chunks_out, [b"", b"ok"])

                def _gen_dl_cancel() -> collections.abc.Iterator[bytes]:
                    raise download_cancel.DownloadCancelledError("inner cancel")
                    yield b""

                with self.assertRaises(download_cancel.DownloadCancelledError):
                    list(
                        download_cancel_scope.iter_cancellable_response_chunks(
                            fake_http_resp,
                            scope_cur,
                            stream_attr="raw",
                            chunk_iter=_gen_dl_cancel(),
                        )
                    )

                def _gen_plain_err() -> collections.abc.Iterator[bytes]:
                    raise OSError("stream broken")
                    yield b""

                with self.assertRaises(OSError):
                    list(
                        download_cancel_scope.iter_cancellable_response_chunks(
                            fake_http_resp,
                            scope_cur,
                            stream_attr="raw",
                            chunk_iter=_gen_plain_err(),
                        )
                    )

            # 8. _wrapped_urlopen fallback (non-default base_urlopen), post-open cancel,
            #    and proxy-init failure closing resp; plus overwritten attr on uninstall.
            closed_flags: list[bool] = []
            ev_uo = threading.Event()
            mode_uo = {"m": "post_cancel"}

            class _ClosableResp:
                headers = {"Content-Length": "4"}
                url = "http://127.0.0.1/a.bin"

                def close(self) -> None:
                    closed_flags.append(True)

            def _fake_urlopen(*_a: object, **_kw: object) -> _ClosableResp:
                if mode_uo["m"] == "post_cancel":
                    ev_uo.set()
                return _ClosableResp()

            with (
                mock.patch.object(
                    urllib.request, "urlopen", side_effect=_fake_urlopen, autospec=True
                ),
                download_cancel.cancellable_third_party_downloads(ev_uo),
            ):
                with self.assertRaises(download_cancel.DownloadCancelledError):
                    urllib.request.urlopen("http://127.0.0.1/a.bin")
                self.assertEqual(len(closed_flags), 1)

                # Proxy-init failure closes resp and re-raises.
                ev_uo.clear()
                mode_uo["m"] = "proxy_err"
                with (
                    mock.patch.object(
                        download_cancel,
                        "extract_socket",
                        side_effect=RuntimeError("extract boom"),
                        autospec=True,
                    ),
                    self.assertRaises(RuntimeError),
                ):
                    urllib.request.urlopen("http://127.0.0.1/a.bin")
                self.assertEqual(len(closed_flags), 2)

            # 9. get_xet_session unscoped passthrough & cancel-during-init;
            #    xet_get _tqdm_bar, non-type tqdm_class, update(None), cancelled generic err.
            ev_xet = threading.Event()
            xet_aborts: list[bool] = []

            def _get_sess_unscoped_or_cancel() -> object:
                if mode_uo["m"] == "cancel_sess":
                    ev_xet.set()
                return object()

            fake_xet = types.SimpleNamespace(
                _GLOBAL_XET_HOLDER=types.SimpleNamespace(_session=object()),
                abort_xet_session=lambda: xet_aborts.append(True),
                get_xet_session=_get_sess_unscoped_or_cancel,
            )

            def _xet_variants(
                *,
                incomplete_path: pathlib.Path,
                xet_file_data: object,
                headers: dict[str, str],
                expected_size: int | None = None,
                displayed_filename: str | None = None,
                tqdm_class: object = None,
                _tqdm_bar: object = None,
            ) -> None:
                del incomplete_path, xet_file_data, headers, displayed_filename
                if _tqdm_bar is not None or not isinstance(tqdm_class, type):
                    return
                if mode_uo["m"] == "xet_generic_cancel":
                    ev_xet.set()
                    raise RuntimeError("xet rust abort")
                bar = tqdm_class(total=expected_size, disable=True)
                bar.update(None)
                bar.update(10)

            class _VarTqdm:
                def __init__(
                    self,
                    *,
                    total: int | None = None,
                    disable: bool = False,
                    initial: int = 0,
                ) -> None:
                    del disable
                    self.total = total
                    self.n = initial

                def update(self, n: int | float | None = 1) -> None:
                    if n is not None:
                        self.n += int(n)

            fake_var_fd = types.SimpleNamespace(xet_get=_xet_variants)
            fake_var_utils = types.SimpleNamespace(tqdm=_VarTqdm)
            with (
                _override_sys_module("huggingface_hub.utils", fake_var_utils),
                _override_sys_module("huggingface_hub.utils._xet", fake_xet),
                _override_sys_module("huggingface_hub.file_download", fake_var_fd),
                download_cancel.cancellable_third_party_downloads(ev_xet),
            ):
                # Unscoped sibling thread calls get_xet_session -> passthrough.
                mode_uo["m"] = "ok"
                unscoped_sess: list[bool] = []

                def _call_sess() -> None:
                    unscoped_sess.append(fake_xet.get_xet_session() is not None)

                t_s = threading.Thread(target=_call_sess, daemon=True)
                t_s.start()
                t_s.join(timeout=3.0)
                self.assertEqual(unscoped_sess, [True])

                # _tqdm_bar passed, non-type tqdm_class, and update(None).
                fake_var_fd.xet_get(
                    incomplete_path=pathlib.Path("/tmp/a.inc"),
                    xet_file_data=object(),
                    headers={},
                    _tqdm_bar=object(),
                )
                fake_var_fd.xet_get(
                    incomplete_path=pathlib.Path("/tmp/a.inc"),
                    xet_file_data=object(),
                    headers={},
                    tqdm_class=123,
                )
                fake_var_fd.xet_get(
                    incomplete_path=pathlib.Path("/tmp/a.inc"),
                    xet_file_data=object(),
                    headers={},
                    expected_size=100,
                )

                # Generic exception after cancel -> abort + DownloadCancelledError.
                mode_uo["m"] = "xet_generic_cancel"
                with self.assertRaises(download_cancel.DownloadCancelledError):
                    fake_var_fd.xet_get(
                        incomplete_path=pathlib.Path("/tmp/a.inc"),
                        xet_file_data=object(),
                        headers={},
                    )

                # get_xet_session cancelled mid-call -> abort + DownloadCancelledError.
                ev_xet.clear()
                mode_uo["m"] = "cancel_sess"
                with self.assertRaises(download_cancel.DownloadCancelledError):
                    fake_xet.get_xet_session()

            # 10. _uninstall_hooks_locked skips attrs overwritten by external code.
            orig_u = urllib.request.urlopen
            custom_fn = lambda *a, **k: None  # noqa: E731
            try:
                with download_cancel.cancellable_third_party_downloads(
                    threading.Event()
                ):
                    urllib.request.urlopen = custom_fn  # type: ignore[assignment]
                self.assertIs(urllib.request.urlopen, custom_fn)
            finally:
                urllib.request.urlopen = orig_u
        finally:
            stop_srv.set()
            t_acc.join(timeout=2.0)
            for c in accepted_socks:
                with contextlib.suppress(OSError):
                    c.close()
            listener.close()

    def test_socket_stub_httpx_httpcore_parity_without_optional_packages(self) -> None:
        # Always verify the socket-backed httpx/httpcore stubs locally too so CI
        # environments without httpx/httpcore installed exercise identical hooks.
        srv, base_url, _arrived, release = _start_stalled_http_server(
            initial_chunk=b"z" * 1024,
            total_len=500_000,
            content_range="bytes 1000-500999/501000",
        )
        cancel_ev = threading.Event()
        got_progress = threading.Event()
        progress: list[tuple[str, int, int | None]] = []

        def _on_prog(lbl: str, d: int, t: int | None) -> None:
            progress.append((lbl, d, t))
            got_progress.set()

        def _cancel_after_first_chunk() -> None:
            if got_progress.wait(timeout=3.0):
                cancel_ev.set()

        t_c = threading.Thread(target=_cancel_after_first_chunk, daemon=True)
        t_c.start()
        try:
            with (
                _http_client_modules(force_stub=True) as (
                    fake_httpx,
                    _fake_httpcore,
                    _fake_sync,
                ),
                download_cancel.cancellable_third_party_downloads(
                    cancel_ev,
                    on_progress=_on_prog,
                ),
                self.assertRaises(download_cancel.DownloadCancelledError),
                fake_httpx.Client(timeout=5.0) as client,
                client.stream("GET", f"{base_url}/m-a-p/MERT-v1-330M/model.bin") as r,
            ):
                for _chunk in r.iter_bytes(chunk_size=65536):
                    pass
            self.assertTrue(
                any(lbl == "MERT" and t == 501_000 for lbl, _, t in progress)
            )
        finally:
            release.set()
            t_c.join(timeout=2.0)
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
