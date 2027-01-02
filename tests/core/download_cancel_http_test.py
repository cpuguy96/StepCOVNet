from __future__ import annotations

import http.server
import pathlib
import socket
import tempfile
import threading
import time
import types
import unittest
import urllib.request

import requests
import torch.hub

from stepcovnet.core import download_cancel, download_cancel_socket
from tests.core import _download_cancel_test_helpers as _h


class RealHttpCancellationAdvancedTest(unittest.TestCase):
    def test_torch_hub_download_url_to_file_aborts_promptly_and_cleans_partial(
        self,
    ) -> None:
        srv, base_url, arrived, release = _h._start_stalled_http_server(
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
            srv, base_url, arrived, release = _h._start_stalled_http_server(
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
                    _h._http_client_modules() as (httpx_mod, _, _),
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
                _h._http_client_modules() as (httpx_mod, _, _),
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
            _h._override_sys_module("huggingface_hub.file_download", fake_ki_fd),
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
            _h._override_sys_module("httpx", broken_httpx),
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

        # 3. Pre-cancelled scope blocks hf_xet.get_xet_session() before creation.
        pre_cancel = threading.Event()
        pre_cancel.set()
        fake_pre_xet = types.SimpleNamespace(get_xet_session=lambda: object())
        with (
            _h._override_sys_module("huggingface_hub.utils._xet", fake_pre_xet),
            download_cancel.cancellable_third_party_downloads(pre_cancel),
            self.assertRaises(download_cancel.DownloadCancelledError),
        ):
            fake_pre_xet.get_xet_session()

    def test_socket_stub_httpx_httpcore_parity_without_optional_packages(self) -> None:
        # Always verify the socket-backed httpx/httpcore stubs locally too so CI
        # environments without httpx/httpcore installed exercise identical hooks.
        srv, base_url, _arrived, release = _h._start_stalled_http_server(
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
                _h._http_client_modules(force_stub=True) as (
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
