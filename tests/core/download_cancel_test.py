from __future__ import annotations

import http.server
import pathlib
import socket
import threading
import time
import types
import unittest
import urllib.error
import urllib.request

import requests

from stepcovnet.core import download_cancel, download_cancel_scope
from tests.core import _download_cancel_test_helpers as _h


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
        with _h._override_sys_module("huggingface_hub.utils._xet", fake_mod):
            download_cancel.abort_hf_xet_if_active()
        self.assertEqual(aborted, [True])

        idle_mod = types.SimpleNamespace(
            _GLOBAL_XET_HOLDER=types.SimpleNamespace(_session=None),
            abort_xet_session=lambda: aborted.append(False),
        )
        with _h._override_sys_module("huggingface_hub.utils._xet", idle_mod):
            download_cancel.abort_hf_xet_if_active()
        self.assertEqual(aborted, [True])

        no_fn_mod = types.SimpleNamespace(
            _GLOBAL_XET_HOLDER=types.SimpleNamespace(_session=object()),
        )
        with _h._override_sys_module("huggingface_hub.utils._xet", no_fn_mod):
            download_cancel.abort_hf_xet_if_active()
        self.assertEqual(aborted, [True])

        with _h._override_sys_module("huggingface_hub.utils._xet", None):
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
        srv, base_url, arrived, release = _h._start_stalled_http_server(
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
        srv, base_url, arrived, release = _h._start_stalled_http_server(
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
        srv, base_url, arrived, release = _h._start_stalled_http_server(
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
                _h._http_client_modules() as (httpx_mod, _, _),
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
        srv, base_url, arrived, release = _h._start_stalled_http_server(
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
                _h._http_client_modules() as (httpx_mod, _, _),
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
                _h._http_client_modules() as (httpx_mod, _, _),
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

            # Nested scopes restore outer scope; default-timeout urlopen and
            # __getattr__ work; non-cancelled errors propagate cleanly.
            outer_ev = threading.Event()
            inner_ev = threading.Event()
            with (
                _h._http_client_modules() as (httpx_mod, _, _),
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
                _h._override_sys_module("huggingface_hub.file_download", fake_hf_fd),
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
                _h._override_sys_module("huggingface_hub.file_download", fake_hf0_fd),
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
            _h._override_sys_module("huggingface_hub.file_download", fake_hf_fd),
            _h._override_sys_module("huggingface_hub.utils", fake_hf_utils),
            _h._override_sys_module("huggingface_hub.utils._xet", fake_xet_mod),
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


if __name__ == "__main__":
    unittest.main()
