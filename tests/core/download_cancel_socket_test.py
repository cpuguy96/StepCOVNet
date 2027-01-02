from __future__ import annotations

import collections.abc
import contextlib
import http.server
import socket
import ssl
import sys
import threading
import types
import unittest
import urllib.request

from stepcovnet.core import download_cancel, download_cancel_socket


class DownloadCancelSocketTest(unittest.TestCase):
    def test_facade_identity_and_redirect_label_range_helpers(self) -> None:
        for name in (
            "DownloadCancelledError",
            "SafeRedirectHandler",
            "CancelSocketTracker",
            "extract_socket",
            "abort_socket",
            "abort_hf_xet_if_active",
            "infer_download_label",
            "build_cancellable_opener",
        ):
            self.assertIn(name, download_cancel.__all__)
            self.assertIs(
                getattr(download_cancel, name),
                getattr(download_cancel_socket, name),
            )

        # SafeRedirectHandler permits safe HTTP(S) and blocks downgrades/non-HTTP
        handler = download_cancel_socket.SafeRedirectHandler()
        https_req = urllib.request.Request("https://cdn.example/a.pt")
        http_req = urllib.request.Request("http://cdn.example/a.pt")
        self.assertIsNotNone(
            handler.redirect_request(
                https_req, None, 302, "Found", {}, "https://cdn.example/b.pt"
            )
        )
        self.assertIsNotNone(
            handler.redirect_request(
                http_req, None, 302, "Found", {}, "https://cdn.example/b.pt"
            )
        )
        self.assertIsNotNone(
            handler.redirect_request(
                http_req, None, 302, "Found", {}, "http://cdn.example/b.pt"
            )
        )
        for req, bad_target in (
            (https_req, "http://cdn.example/b.pt"),
            (https_req, "ftp://cdn.example/b.pt"),
            (http_req, "file:///etc/passwd"),
        ):
            with self.assertRaises(ValueError):
                handler.redirect_request(req, None, 302, "Found", {}, bad_target)

        # infer_download_label: known backbones, Content-Disposition, URL, fallback
        self.assertEqual(
            download_cancel_socket.infer_download_label(["https://x/final0.ckpt"]),
            "Beat This!",
        )
        self.assertEqual(
            download_cancel_socket.infer_download_label(["https://x/hdemucs_mmi.th"]),
            "HDemucs",
        )
        self.assertEqual(
            download_cancel_socket.infer_download_label(
                ["https://hf.co/m-a-p/MERT-v1"]
            ),
            "MERT",
        )
        self.assertEqual(
            download_cancel_socket.infer_download_label(["https://hf.co/OpenMuQ/MuQ"]),
            "MuQ",
        )
        self.assertEqual(
            download_cancel_socket.infer_download_label(["https://hf.co/omar_rq"]),
            "OMAR-RQ",
        )
        self.assertEqual(
            download_cancel_socket.infer_download_label(
                ["https://x/blob"],
                content_disposition="attachment; filename*=UTF-8''dir%2Fmodel%20v1.pt",
            ),
            "model v1.pt",
        )
        self.assertEqual(
            download_cancel_socket.infer_download_label(
                ["https://x/blob"],
                content_disposition='attachment; filename="plain_weights.pt"',
            ),
            "plain_weights.pt",
        )
        self.assertEqual(
            download_cancel_socket.infer_download_label(
                ["https://x/releases/custom_model.bin"]
            ),
            "custom_model.bin",
        )
        self.assertEqual(
            download_cancel_socket.infer_download_label(
                ["https://x/"], fallback="custom"
            ),
            "custom",
        )

        # is_model_download checks URL, Content-Disposition extension, & size boundary
        self.assertTrue(
            download_cancel_socket.is_model_download(["https://x/weights.safetensors"])
        )
        self.assertTrue(
            download_cancel_socket.is_model_download(
                ["https://x/blob"],
                content_disposition='attachment; filename="encoder.onnx"',
            )
        )
        self.assertTrue(
            download_cancel_socket.is_model_download(
                ["https://x/blob"],
                total_bytes=download_cancel_socket._MIN_PROGRESS_REPORT_BYTES,
            )
        )
        self.assertFalse(
            download_cancel_socket.is_model_download(
                ["https://x/blob"],
                total_bytes=download_cancel_socket._MIN_PROGRESS_REPORT_BYTES - 1,
            )
        )
        self.assertFalse(
            download_cancel_socket.is_model_download(
                ["https://x/config.json"], total_bytes=128
            )
        )

        # parse_content_range_offset_and_total handles Range, open total, & fallbacks
        self.assertEqual(
            download_cancel_socket.parse_content_range_offset_and_total(
                {"Content-Range": "bytes 100-199/500"}
            ),
            (100, 500),
        )
        self.assertEqual(
            download_cancel_socket.parse_content_range_offset_and_total(
                {"Content-Range": "bytes 50-99/*"}
            ),
            (50, None),
        )
        self.assertEqual(
            download_cancel_socket.parse_content_range_offset_and_total(
                {"Content-Range": "invalid-header", "Content-Length": "2048"}
            ),
            (0, 2048),
        )
        self.assertEqual(
            download_cancel_socket.parse_content_range_offset_and_total(
                {"Content-Length": "not-a-number"}
            ),
            (0, None),
        )
        self.assertEqual(
            download_cancel_socket.parse_content_range_offset_and_total(None),
            (0, None),
        )

    def test_extract_socket_abort_socket_and_tracker_lifecycle(self) -> None:
        s1, s2 = socket.socketpair()
        try:
            wrapped = types.SimpleNamespace(raw=types.SimpleNamespace(_sock=s1))
            self.assertIs(download_cancel_socket.extract_socket(wrapped), s1)
            self.assertIsNone(download_cancel_socket.extract_socket(None))

            # Cycle guard stops cleanly instead of recursing forever
            cyclic = types.SimpleNamespace()
            cyclic.raw = cyclic
            self.assertIsNone(download_cancel_socket.extract_socket(cyclic))

            # Depth limit (>8) returns None; custom __dict__ fallback finds socket
            deep: object = s1
            for _ in range(10):
                deep = types.SimpleNamespace(raw=deep)
            self.assertIsNone(download_cancel_socket.extract_socket(deep))

            custom_holder = types.SimpleNamespace(hidden_transport=s1)
            self.assertIs(download_cancel_socket.extract_socket(custom_holder), s1)

            # abort_socket shuts down peer-visible connection and ignores None/closed
            download_cancel_socket.abort_socket(None)
            download_cancel_socket.abort_socket(s1)
            s2.settimeout(1.0)
            self.assertEqual(s2.recv(1), b"")
        finally:
            s1.close()
            s2.close()
        download_cancel_socket.abort_socket(s1)

        # Tracker watcher aborts callbacks & prunes dead/closed/bad-fileno sockets
        s_live, s_peer = socket.socketpair()
        s_closed, s_closed_peer = socket.socketpair()
        s_closed.close()
        s_closed_peer.close()
        try:
            ev = threading.Event()
            aborted_event = threading.Event()
            tracker = download_cancel_socket.CancelSocketTracker(ev)
            # __exit__ before __enter__ is a safe no-op
            tracker.__exit__(None, None, None)

            with tracker:
                # Re-entering an active tracker raises RuntimeError
                with self.assertRaises(RuntimeError):
                    tracker.__enter__()

                class _BadFilenoSock(socket.socket):
                    def fileno(self) -> int:
                        raise OSError("bad fd")

                bad_sock = _BadFilenoSock()
                try:
                    tracker.register_socket(None)
                    tracker.register_socket(s_closed)
                    tracker.register_socket(bad_sock)
                    tracker.register_socket(s_live)
                    tracker.register_socket(s_live)
                finally:
                    socket.socket.close(bad_sock)

                def _raising_cb() -> None:
                    raise RuntimeError("callback error suppressed")

                tracker.register_abort_callback(_raising_cb)
                tracker.register_abort_callback(aborted_event.set)
                tracker.register_abort_callback(aborted_event.set)
                ev.set()
                self.assertTrue(aborted_event.wait(timeout=1.0))
                s_peer.settimeout(1.0)
                self.assertEqual(s_peer.recv(1), b"")

            # Registering on an already-cancelled tracker aborts immediately
            with self.assertRaises(download_cancel_socket.DownloadCancelledError):
                tracker.register_socket(None)
            cb_now: list[bool] = []
            with self.assertRaises(download_cancel_socket.DownloadCancelledError):
                tracker.register_abort_callback(lambda: cb_now.append(True))
            self.assertEqual(cb_now, [True])
        finally:
            s_live.close()
            s_peer.close()

    def test_build_cancellable_opener_and_xet_helper(self) -> None:
        class _OkHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                body = b"opener-ok"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OkHandler)
        url = f"http://127.0.0.1:{srv.server_address[1]}/model.pt"
        threading.Thread(
            target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        try:
            ev = threading.Event()
            with download_cancel_socket.CancelSocketTracker(ev) as tracker:
                opener = download_cancel_socket.build_cancellable_opener(
                    download_cancel_socket.SafeRedirectHandler(),
                    cancel_event=ev,
                    tracker=tracker,
                )
                with opener.open(url, timeout=2.0) as resp:
                    self.assertEqual(resp.read(), b"opener-ok")

            # Pre-cancelled event aborts HTTP and HTTPS (with SSL context) early
            ev.set()
            tls_ctx = ssl.create_default_context()
            tls_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            with download_cancel_socket.CancelSocketTracker(ev) as pre_tracker:
                pre_opener = download_cancel_socket.build_cancellable_opener(
                    download_cancel_socket.SafeRedirectHandler(),
                    cancel_event=ev,
                    tracker=pre_tracker,
                    context=tls_ctx,
                )
                with self.assertRaises(download_cancel_socket.DownloadCancelledError):
                    pre_opener.open(url, timeout=2.0)
                with self.assertRaises(download_cancel_socket.DownloadCancelledError):
                    pre_opener.open("https://127.0.0.1:1/model.pt", timeout=2.0)
        finally:
            srv.shutdown()
            srv.server_close()

        # abort_hf_xet_if_active: absent, no holder, _session=None, missing fn, err, ok
        xet_key = "huggingface_hub.utils._xet"
        sentinel = object()

        @contextlib.contextmanager
        def _patch_xet(fake_mod: object | None) -> collections.abc.Iterator[None]:
            prev = sys.modules.get(xet_key, sentinel)
            try:
                if fake_mod is None:
                    sys.modules.pop(xet_key, None)
                else:
                    sys.modules[xet_key] = fake_mod  # type: ignore[assignment]
                yield
            finally:
                if prev is sentinel:
                    sys.modules.pop(xet_key, None)
                else:
                    sys.modules[xet_key] = prev  # type: ignore[assignment]

        with _patch_xet(None):
            download_cancel_socket.abort_hf_xet_if_active()

        with _patch_xet(types.SimpleNamespace(_GLOBAL_XET_HOLDER=None)):
            download_cancel_socket.abort_hf_xet_if_active()

        no_session_calls: list[bool] = []
        no_session = types.SimpleNamespace(
            _GLOBAL_XET_HOLDER=types.SimpleNamespace(_session=None),
            abort_xet_session=lambda: no_session_calls.append(True),
        )
        with _patch_xet(no_session):
            download_cancel_socket.abort_hf_xet_if_active()
            self.assertEqual(no_session_calls, [])

        no_abort_fn = types.SimpleNamespace(
            _GLOBAL_XET_HOLDER=types.SimpleNamespace(_session=object()),
        )
        with _patch_xet(no_abort_fn):
            download_cancel_socket.abort_hf_xet_if_active()

        raising_calls: list[bool] = []

        def _boom_xet() -> None:
            raising_calls.append(True)
            raise RuntimeError("boom")

        raising_xet = types.SimpleNamespace(
            _GLOBAL_XET_HOLDER=types.SimpleNamespace(_session=object()),
            abort_xet_session=_boom_xet,
        )
        with _patch_xet(raising_xet):
            download_cancel_socket.abort_hf_xet_if_active()
            self.assertEqual(raising_calls, [True])

        called: list[bool] = []
        active_xet = types.SimpleNamespace(
            _GLOBAL_XET_HOLDER=types.SimpleNamespace(_session=object()),
            abort_xet_session=lambda: called.append(True),
        )
        with _patch_xet(active_xet):
            download_cancel_socket.abort_hf_xet_if_active()
            self.assertEqual(called, [True])


if __name__ == "__main__":
    unittest.main()
