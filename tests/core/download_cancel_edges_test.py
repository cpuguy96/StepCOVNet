from __future__ import annotations

import collections.abc
import contextlib
import importlib
import io
import pathlib
import socket
import ssl
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from unittest import mock

from stepcovnet.core import (
    download_cancel,
    download_cancel_scope,
    download_cancel_socket,
)
from tests.core import _download_cancel_test_helpers as _h


class DownloadCancelEdgesTest(unittest.TestCase):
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

        # Open a loopback TCP listener for HTTP post-connect & HTTPS fake-SSL tests.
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
            # cancel, DownloadCancelledError, plain OSError, clean handshake,
            # and proxy tunnel!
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

            # Cancelled HTTPS proxy tunnel turns OSError into DownloadCancelledError.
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

            # 5. _wrapped_ssl_wrap_socket unscoped, non-cancelled OSError,
            #    DownloadCancelledError,
            #    and httpcore SyncStream.start_tls!
            with (
                _h._http_client_modules() as (_, httpcore_mod, httpcore_sync_mod),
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
                        _h._tls12_client_context().wrap_socket(
                            c_sock, server_hostname="localhost"
                        )
                finally:
                    c_sock.close()

                # httpcore SyncStream.start_tls inside scope registers socket and
                # propagates TLS error.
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
                            ssl_context=_h._tls12_client_context(),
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
                            ok_ssl = _h._tls12_client_context().wrap_socket(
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
                            _h._tls12_client_context().wrap_socket(
                                s_w3, server_hostname="localhost"
                            )
                    finally:
                        s_w3.close()
                        s_w4.close()

                    s_w5, s_w6 = socket.socketpair()
                    try:
                        with self.assertRaises(download_cancel.DownloadCancelledError):
                            _h._tls12_client_context().wrap_socket(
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

                # create_connection succeeding right as cancel fires closes sock
                # and raises.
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
            #    and proxy-init failure closing resp; plus overwritten attr
            #    on uninstall.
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
            #    xet_get _tqdm_bar, non-type tqdm_class, update(None), and
            #    cancelled generic err.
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
                _h._override_sys_module("huggingface_hub.utils", fake_var_utils),
                _h._override_sys_module("huggingface_hub.utils._xet", fake_xet),
                _h._override_sys_module("huggingface_hub.file_download", fake_var_fd),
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


if __name__ == "__main__":
    unittest.main()
