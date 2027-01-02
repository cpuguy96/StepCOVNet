from __future__ import annotations

import collections.abc
import importlib
import io
import socket
import threading
import time
import types
import unittest
from unittest import mock

from stepcovnet.core import download_cancel_scope, download_cancel_socket


class _MemResp:
    headers: dict[str, str]
    url: str

    def __init__(
        self,
        payload: bytes,
        *,
        url: str = "https://cdn.example/model.pt",
        headers: dict[str, str] | None = None,
        fail_on_read: BaseException | None = None,
        fail_on_readline: BaseException | None = None,
    ) -> None:
        self._buf = io.BytesIO(payload)
        self.url = url
        self.headers = (
            headers if headers is not None else {"Content-Length": str(len(payload))}
        )
        self.fail_on_read = fail_on_read
        self.fail_on_readline = fail_on_readline
        self.closed = False
        self.extra_tag = "preserved-attr"

    def read(self, n: int = -1) -> bytes:
        if self.fail_on_read is not None:
            raise self.fail_on_read
        return self._buf.read(n)

    def readline(self, limit: int = -1) -> bytes:
        if self.fail_on_readline is not None:
            raise self.fail_on_readline
        return self._buf.readline(limit)

    def close(self) -> None:
        self.closed = True


class DownloadCancelScopeTest(unittest.TestCase):
    def test_download_scope_progress_throttling_and_preload(self) -> None:
        ev = threading.Event()
        events: list[tuple[str, int, int | None]] = []
        with download_cancel_socket.CancelSocketTracker(ev) as tracker:
            scope = download_cancel_scope.DownloadScope(
                cancel_event=ev,
                tracker=tracker,
                on_progress=lambda lbl, done, total: events.append((lbl, done, total)),
            )
            scope.check_cancelled()
            with mock.patch.object(
                time,
                "monotonic",
                side_effect=[1.0, 1.05, 1.18, 1.20, 1.21, 1.50, 1.51],
                autospec=True,
            ):
                scope.report_progress("MERT", 10, 100)
                # Within throttle interval + same label + not finished -> skipped
                scope.report_progress("MERT", 20, 100)
                # Mid-threshold (dt=0.18s in [0.12, 0.24)): same pct -> skipped
                scope.report_progress("MERT", 10, 100)
                # Mid-threshold (dt=0.20s in [0.12, 0.24)): pct changed -> flushed
                scope.report_progress("MERT", 25, 100)
                # Label change flushes immediately even inside throttle window
                scope.report_progress("MuQ", 1, None)
                # Elapsed >= 2 * throttle interval flushes and handles total=0
                scope.report_progress("MuQ", 5, 0)
                # Final completion (done >= total) flushes inside throttle window
                scope.report_progress("MuQ", 10, 10)
            self.assertEqual(
                events,
                [
                    ("MERT", 10, 100),
                    ("MERT", 25, 100),
                    ("MuQ", 1, None),
                    ("MuQ", 5, 0),
                    ("MuQ", 10, 10),
                ],
            )

            # Cancelled scope suppresses progress and raises on check_cancelled
            ev.set()
            scope.report_progress("MuQ", 10, 10)
            self.assertEqual(len(events), 5)
            with self.assertRaises(download_cancel_socket.DownloadCancelledError):
                scope.check_cancelled()

            # on_progress=None is a clean no-op
            ev.clear()
            silent_scope = download_cancel_scope.DownloadScope(
                cancel_event=ev, tracker=tracker, on_progress=None
            )
            silent_scope.report_progress("MERT", 10, 100)

        # preload_hook_modules returns loaded optional modules & skips missing ones
        fake_req = types.ModuleType("requests")

        def _fake_import(name: str) -> types.ModuleType:
            if name == "requests":
                return fake_req
            raise ImportError(name)

        with mock.patch.object(
            importlib, "import_module", side_effect=_fake_import, autospec=True
        ):
            loaded = download_cancel_scope.preload_hook_modules()
        self.assertEqual(loaded, {"requests": fake_req})

    def test_cancellable_urllib_response_reads_progress_and_errors(self) -> None:
        ev = threading.Event()
        events: list[tuple[str, int, int | None]] = []
        s1, s2 = socket.socketpair()
        try:
            with download_cancel_socket.CancelSocketTracker(ev) as tracker:
                scope = download_cancel_scope.DownloadScope(
                    cancel_event=ev,
                    tracker=tracker,
                    on_progress=lambda lbl, done, total: events.append(
                        (lbl, done, total)
                    ),
                )

                # Multi-chunk read (> CANCEL_CHUNK_BYTES) + full EOF read + __getattr__
                extract_calls: list[object] = []

                def _custom_extract(obj: object) -> socket.socket | None:
                    extract_calls.append(obj)
                    return s1

                big_len = download_cancel_socket.CANCEL_CHUNK_BYTES + 17
                payload = b"a" * big_len + b"tail"
                raw_big = _MemResp(payload)
                with download_cancel_scope.CancellableUrllibResponse(
                    raw_big,
                    scope,
                    url="https://cdn.example/model.pt",
                    extract_socket_fn=_custom_extract,
                ) as wrapped:
                    self.assertEqual(wrapped.extra_tag, "preserved-attr")
                    self.assertEqual(wrapped.read(0), b"")
                    self.assertEqual(wrapped.read(big_len), b"a" * big_len)
                    self.assertEqual(wrapped.read(), b"tail")
                self.assertTrue(raw_big.closed)
                self.assertEqual(extract_calls, [raw_big])
                self.assertTrue(events)
                self.assertEqual(events[-1][1], len(payload))
                self.assertEqual(events[-1][2], len(payload))
                with download_cancel_scope.CancellableUrllibResponse(
                    _MemResp(b"full-neg"), scope, url="https://cdn.example/model.pt"
                ) as neg_wrapped:
                    self.assertEqual(neg_wrapped.read(-1), b"full-neg")

                # readline & iteration
                raw_lines = _MemResp(b"alpha\nbeta\n")
                with download_cancel_scope.CancellableUrllibResponse(
                    raw_lines, scope, url="https://cdn.example/model.pt"
                ) as line_wrapped:
                    self.assertEqual(list(line_wrapped), [b"alpha\n", b"beta\n"])

                # Non-cancelled OSError propagates; cancelled OSError becomes cancel
                raw_err = _MemResp(b"", fail_on_read=OSError("disk hiccup"))
                err_wrapped = download_cancel_scope.CancellableUrllibResponse(
                    raw_err, scope, url="https://cdn.example/model.pt"
                )
                with self.assertRaises(OSError):
                    err_wrapped.read(4)

                raw_rl_err = _MemResp(b"", fail_on_readline=OSError("line hiccup"))
                rl_wrapped = download_cancel_scope.CancellableUrllibResponse(
                    raw_rl_err, scope, url="https://cdn.example/model.pt"
                )
                with self.assertRaises(OSError):
                    rl_wrapped.readline()

                class _CancelOnRead(_MemResp):
                    def read(self, n: int = -1) -> bytes:
                        ev.set()
                        raise OSError("socket closed")

                    def readline(self, limit: int = -1) -> bytes:
                        ev.set()
                        raise OSError("socket closed")

                c_read = download_cancel_scope.CancellableUrllibResponse(
                    _CancelOnRead(b"xyz"), scope, url="https://cdn.example/model.pt"
                )
                with self.assertRaises(download_cancel_socket.DownloadCancelledError):
                    c_read.read(3)

                ev.clear()
                c_rl = download_cancel_scope.CancellableUrllibResponse(
                    _CancelOnRead(b"xyz\n"), scope, url="https://cdn.example/model.pt"
                )
                with self.assertRaises(download_cancel_socket.DownloadCancelledError):
                    c_rl.readline()
        finally:
            s1.close()
            s2.close()

    def test_iter_cancellable_response_chunks_branches(self) -> None:
        ev = threading.Event()
        events: list[tuple[str, int, int | None]] = []
        s1, s2 = socket.socketpair()
        try:
            with download_cancel_socket.CancelSocketTracker(ev) as tracker:
                scope = download_cancel_scope.DownloadScope(
                    cancel_event=ev,
                    tracker=tracker,
                    on_progress=lambda lbl, done, total: events.append(
                        (lbl, done, total)
                    ),
                )
                extracted: list[object] = []

                def _extract_fn(obj: object) -> socket.socket | None:
                    extracted.append(obj)
                    return s1

                # History URL + Content-Range + Content-Disposition + empty chunk
                fake_resp = types.SimpleNamespace(
                    history=[types.SimpleNamespace(url="https://hf.co/m-a-p/MERT-v1")],
                    url="https://cdn.example/blob",
                    headers={
                        "Content-Range": "bytes 10-15/16",
                        "Content-Disposition": 'attachment; filename="weights.pt"',
                    },
                    raw=object(),
                )
                out = list(
                    download_cancel_scope.iter_cancellable_response_chunks(
                        fake_resp,
                        scope,
                        stream_attr="raw",
                        chunk_iter=iter([b"", b"abc", b"def"]),
                        extract_socket_fn=_extract_fn,
                    )
                )
                self.assertEqual(out, [b"", b"abc", b"def"])
                self.assertEqual(extracted, [fake_resp.raw])
                self.assertEqual(events[-1], ("MERT", 16, 16))

                # Mid-stream cancellation raises DownloadCancelledError
                def _cancel_mid() -> collections.abc.Iterator[bytes]:
                    yield b"one"
                    ev.set()
                    yield b"two"

                with self.assertRaises(download_cancel_socket.DownloadCancelledError):
                    list(
                        download_cancel_scope.iter_cancellable_response_chunks(
                            fake_resp,
                            scope,
                            stream_attr="raw",
                            chunk_iter=_cancel_mid(),
                        )
                    )
                ev.clear()

                # Direct DownloadCancelledError and non-cancelled OSError pass through
                class _RaisingIter:
                    def __init__(self, exc: BaseException) -> None:
                        self._exc = exc

                    def __iter__(self) -> _RaisingIter:
                        return self

                    def __next__(self) -> bytes:
                        raise self._exc

                with self.assertRaises(download_cancel_socket.DownloadCancelledError):
                    list(
                        download_cancel_scope.iter_cancellable_response_chunks(
                            fake_resp,
                            scope,
                            stream_attr="raw",
                            chunk_iter=_RaisingIter(
                                download_cancel_socket.DownloadCancelledError(
                                    "explicit"
                                )
                            ),
                        )
                    )

                with self.assertRaises(OSError):
                    list(
                        download_cancel_scope.iter_cancellable_response_chunks(
                            fake_resp,
                            scope,
                            stream_attr="raw",
                            chunk_iter=_RaisingIter(OSError("transient reset")),
                        )
                    )

                # Non-DownloadCancelledError while cancelled -> DownloadCancelledError
                class _CancelThenErrorIter:
                    def __iter__(self) -> _CancelThenErrorIter:
                        return self

                    def __next__(self) -> bytes:
                        ev.set()
                        raise OSError("aborted mid-iter")

                with self.assertRaises(download_cancel_socket.DownloadCancelledError):
                    list(
                        download_cancel_scope.iter_cancellable_response_chunks(
                            fake_resp,
                            scope,
                            stream_attr="raw",
                            chunk_iter=_CancelThenErrorIter(),
                        )
                    )
                ev.clear()
        finally:
            s1.close()
            s2.close()

    def test_accepts_kwarg_and_send_create_connection_wrappers(self) -> None:
        def _fn_kw(*, tqdm_class: object = None) -> object:
            return tqdm_class

        def _fn_var(**kwargs: object) -> object:
            return kwargs

        self.assertTrue(download_cancel_scope.accepts_kwarg(_fn_kw, "tqdm_class"))
        self.assertTrue(download_cancel_scope.accepts_kwarg(_fn_var, "anything"))
        self.assertFalse(download_cancel_scope.accepts_kwarg(_fn_kw, "missing"))
        self.assertFalse(download_cancel_scope.accepts_kwarg(object(), "tqdm_class"))

        ev = threading.Event()
        with download_cancel_socket.CancelSocketTracker(ev) as tracker:
            scope = download_cancel_scope.DownloadScope(
                cancel_event=ev, tracker=tracker, on_progress=None
            )
            active: list[download_cancel_scope.DownloadScope | None] = [None]

            def _orig_send(_self: object, val: str) -> str:
                if val == "cancel":
                    ev.set()
                    raise OSError("network abort")
                if val == "err":
                    raise OSError("plain failure")
                return f"sent:{val}"

            wrapped_send = download_cancel_scope.make_cancellable_send(
                _orig_send, get_scope=lambda: active[0]
            )
            # Unscoped passthrough, scoped success, non-cancelled OSError, cancel error
            self.assertEqual(wrapped_send(object(), "unscoped"), "sent:unscoped")
            active[0] = scope
            self.assertEqual(wrapped_send(object(), "ok"), "sent:ok")
            with self.assertRaises(OSError):
                wrapped_send(object(), "err")
            with self.assertRaises(download_cancel_socket.DownloadCancelledError):
                wrapped_send(object(), "cancel")
            # Pre-cancelled scope aborts before calling _orig_send
            with self.assertRaises(download_cancel_socket.DownloadCancelledError):
                wrapped_send(object(), "ok")
            ev.clear()

            # make_cancellable_create_connection: unscoped, scoped, errors, post-cancel
            s1, s2 = socket.socketpair()
            try:
                active[0] = None
                wrapped_cc = download_cancel_scope.make_cancellable_create_connection(
                    lambda *_a, **_kw: s1, get_scope=lambda: active[0]
                )
                self.assertIs(wrapped_cc(("127.0.0.1", 1)), s1)

                active[0] = scope
                self.assertIs(wrapped_cc(("127.0.0.1", 1)), s1)

                # Non-cancelled orig_create error passes through; cancelled -> cancel
                def _fail_refused(*_a: object, **_kw: object) -> socket.socket:
                    raise OSError("refused")

                err_cc = download_cancel_scope.make_cancellable_create_connection(
                    _fail_refused,
                    get_scope=lambda: active[0],
                )
                with self.assertRaises(OSError):
                    err_cc(("127.0.0.1", 1))

                def _fail_cancelled(*_a: object, **_kw: object) -> socket.socket:
                    ev.set()
                    raise OSError("aborted during connect")

                cancel_cc = download_cancel_scope.make_cancellable_create_connection(
                    _fail_cancelled, get_scope=lambda: active[0]
                )
                with self.assertRaises(download_cancel_socket.DownloadCancelledError):
                    cancel_cc(("127.0.0.1", 1))
                # Pre-cancelled scope raises immediately
                with self.assertRaises(download_cancel_socket.DownloadCancelledError):
                    wrapped_cc(("127.0.0.1", 1))
                ev.clear()

                # Post-connect cancel closes the newly connected socket & raises
                post_sock, post_peer = socket.socketpair()
                post_peer.close()

                def _connect_then_cancel(*_a: object, **_kw: object) -> socket.socket:
                    ev.set()
                    return post_sock

                post_cc = download_cancel_scope.make_cancellable_create_connection(
                    _connect_then_cancel, get_scope=lambda: active[0]
                )
                with self.assertRaises(download_cancel_socket.DownloadCancelledError):
                    post_cc(("127.0.0.1", 1))
                self.assertEqual(post_sock.fileno(), -1)
            finally:
                s1.close()
                s2.close()


if __name__ == "__main__":
    unittest.main()
