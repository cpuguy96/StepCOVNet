import http.client
import json
import os
import pathlib
import queue
import socket
import struct
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

from stepcovnet.core import wsl_gpu
from stepcovnet.desktop import api as desktop_api
from stepcovnet.desktop import models as desktop_models
from stepcovnet.desktop import state as desktop_state


def _make_state(root: pathlib.Path) -> desktop_state.DesktopState:
    gen_stub = mock.Mock(
        spec=[
            "load_arrow_model_auto",
            "generate_output_data",
            "export_stepmania_song_folder",
        ]
    )
    pretrained_stub = mock.Mock(
        spec=["resolve_onset_model_path", "resolve_arrow_model_path"]
    )
    pretrained_stub.resolve_onset_model_path.return_value = "o.pt"
    pretrained_stub.resolve_arrow_model_path.return_value = "a.pt"
    bt_stub = mock.Mock(spec=["load_onset_model_auto"])
    bt_stub.load_onset_model_auto.return_value = "onset"
    return desktop_state.DesktopState(
        app_root=root / "app",
        cache_dir=root / "cache",
        generator_mod=gen_stub,
        beat_tracking_mod=bt_stub,
        pretrained_mod=pretrained_stub,
    )


def _wait_download_done(
    downloads: desktop_models.ModelDownloadManager, dl_id: str
) -> None:
    if not dl_id:
        return
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        snap = downloads.get(dl_id)
        if snap is None or snap.get("status") != "running":
            return
        time.sleep(0.01)


def _request(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: dict | None = None,
) -> tuple[int, http.client.HTTPMessage, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    hdrs = dict(headers or {})
    raw_body: bytes | None = None
    if body is not None:
        raw_body = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
        hdrs["Content-Length"] = str(len(raw_body))
    try:
        conn.request(method, path, body=raw_body, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, resp.headers, resp.read()
    finally:
        conn.close()


def _raw_http_request(port: int, raw_request: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
        sock.sendall(raw_request)
        chunks: list[bytes] = []
        while True:
            data = sock.recv(4096)
            if not data:
                break
            chunks.append(data)
        return b"".join(chunks)


def _rst_close(sock: socket.socket) -> None:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    sock.close()


def _request_and_rst_after_headers(port: int, raw_request: bytes) -> None:
    sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        sock.sendall(raw_request)
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(256)
            if not chunk:
                break
            buf += chunk
    finally:
        _rst_close(sock)


def _open_sse_and_read_first(port: int, path: str) -> tuple[socket.socket, bytes]:
    sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    req = f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode()
    sock.sendall(req)
    buf = b""
    while True:
        hdr_end = buf.find(b"\r\n\r\n")
        if hdr_end != -1 and b"\n\n" in buf[hdr_end + 4 :]:
            break
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf += chunk
    return sock, buf


class RevealInFileManagerTest(unittest.TestCase):
    def test_unc_missing_and_platform_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target_dir = root / "folder"
            target_dir.mkdir()
            target_file = target_dir / "song.sm"
            target_file.write_text("sm", encoding="utf-8")

            self.assertFalse(desktop_api.reveal_in_file_manager("//host/share"))
            self.assertFalse(desktop_api.reveal_in_file_manager(root / "missing.sm"))

            # Windows: file selects in explorer; directory calls os.startfile.
            started: list[str] = []
            with (
                mock.patch.object(desktop_api.sys, "platform", "win32"),
                mock.patch.object(
                    desktop_api.subprocess, "Popen", autospec=True
                ) as popen_mock,
                mock.patch.object(
                    desktop_api.os, "startfile", create=True, new=started.append
                ),
            ):
                self.assertTrue(desktop_api.reveal_in_file_manager(target_file))
                popen_mock.assert_called_once_with(
                    ["explorer", f"/select,{target_file}"]
                )
                self.assertTrue(desktop_api.reveal_in_file_manager(target_dir))
                self.assertEqual(started, [str(target_dir)])

            # macOS: file uses `open -R`; directory uses `open`.
            with (
                mock.patch.object(desktop_api.sys, "platform", "darwin"),
                mock.patch.object(
                    desktop_api.subprocess, "Popen", autospec=True
                ) as popen_mock,
            ):
                self.assertTrue(desktop_api.reveal_in_file_manager(target_file))
                self.assertTrue(desktop_api.reveal_in_file_manager(target_dir))
                self.assertEqual(
                    popen_mock.call_args_list,
                    [
                        mock.call(["open", "-R", str(target_file)]),
                        mock.call(["open", str(target_dir)]),
                    ],
                )

            # Linux: WSL success -> explorer.exe; WSL failure or non-WSL -> xdg-open; OSError -> False.
            wsl_ok = subprocess.CompletedProcess(
                ["wslpath", "-w", str(target_dir)], 0, stdout="C:\\folder\n", stderr=""
            )
            wsl_fail = subprocess.CompletedProcess(
                ["wslpath", "-w", str(target_dir)], 1, stdout="", stderr="err"
            )
            with (
                mock.patch.object(desktop_api.sys, "platform", "linux"),
                mock.patch.object(
                    wsl_gpu, "is_running_in_wsl", autospec=True
                ) as wsl_mock,
                mock.patch.object(
                    desktop_api.subprocess, "run", autospec=True
                ) as run_mock,
                mock.patch.object(
                    desktop_api.subprocess, "Popen", autospec=True
                ) as popen_mock,
            ):
                wsl_mock.return_value = True
                run_mock.return_value = wsl_ok
                self.assertTrue(desktop_api.reveal_in_file_manager(target_file))
                popen_mock.assert_called_with(["explorer.exe", "C:\\folder"])

                run_mock.return_value = wsl_fail
                self.assertTrue(desktop_api.reveal_in_file_manager(target_dir))
                popen_mock.assert_called_with(["xdg-open", str(target_dir)])

                wsl_mock.return_value = False
                self.assertTrue(desktop_api.reveal_in_file_manager(target_dir))
                popen_mock.assert_called_with(["xdg-open", str(target_dir)])

                # Inside AppImage, xdg-open restores original LD_LIBRARY_PATH.
                with mock.patch.dict(
                    desktop_api.os.environ,
                    {
                        "LD_LIBRARY_PATH": "/tmp/appdir/usr/lib",
                        "STEPCOVNET_ORIG_LD_LIBRARY_PATH": "",
                    },
                    clear=False,
                ):
                    self.assertTrue(desktop_api.reveal_in_file_manager(target_dir))
                    self.assertNotIn(
                        "LD_LIBRARY_PATH", popen_mock.call_args.kwargs["env"]
                    )
                with mock.patch.dict(
                    desktop_api.os.environ,
                    {
                        "LD_LIBRARY_PATH": "/orig:/tmp/appdir/usr/lib",
                        "STEPCOVNET_ORIG_LD_LIBRARY_PATH": "/orig",
                    },
                    clear=False,
                ):
                    self.assertTrue(desktop_api.reveal_in_file_manager(target_dir))
                    self.assertEqual(
                        popen_mock.call_args.kwargs["env"]["LD_LIBRARY_PATH"], "/orig"
                    )

                popen_mock.side_effect = OSError("no opener")
                self.assertFalse(desktop_api.reveal_in_file_manager(target_dir))


class DesktopApiEdgeCasesTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.dist = self.root / "dist"
        self.dist.mkdir()
        (self.dist / "index.html").write_text(
            "<html><head><title>Studio</title></head><body>ok</body></html>",
            encoding="utf-8",
        )
        (self.dist / "notes.txt").write_text("hello", encoding="utf-8")
        (self.dist / "blob.stepcovnetunknownext").write_bytes(b"bin")
        self.state = _make_state(self.root)
        self.server = desktop_api.DesktopApiServer(
            self.state, ui_dist_dir=self.dist
        ).start()
        self.port = self.server.port
        self.tok_hdr = {desktop_api.TOKEN_HEADER: self.server.token}

    def tearDown(self) -> None:
        self.server.stop()
        self._tmp.cleanup()

    def test_server_lifecycle_url_default_init_and_idempotent_start_stop(self) -> None:
        self.assertEqual(self.server.url, f"http://127.0.0.1:{self.port}/")
        self.assertIs(self.server.start(), self.server)

        srv = desktop_api.DesktopApiServer(token="explicit-token")
        try:
            self.assertEqual(srv.token, "explicit-token")
            srv.start()
            self.assertIs(srv.start(), srv)
        finally:
            srv.stop()
            srv.stop()

    def test_static_edge_cases_dev_reload_spa_fallback_and_missing_dist(self) -> None:
        # Dev reload script injection when STEPCOVNET_DESKTOP_DEV_RELOAD=1.
        with mock.patch.dict(os.environ, {"STEPCOVNET_DESKTOP_DEV_RELOAD": "1"}):
            st, _, body = _request(
                self.port,
                "GET",
                "/",
                headers={"Origin": f"http://127.0.0.1:{self.port}"},
            )
        self.assertEqual(st, 200)
        self.assertIn("/api/dev/stamp", body.decode("utf-8"))

        # SPA route without file extension falls back to index.html.
        st_spa, _, body_spa = _request(self.port, "GET", "/studio/editor")
        self.assertEqual(st_spa, 200)
        self.assertIn(self.server.token, body_spa.decode("utf-8"))

        # Missing file with extension returns 404.
        st_miss, _, _ = _request(self.port, "GET", "/missing.js")
        self.assertEqual(st_miss, 404)

        # Static asset outside _STATIC_MIME_TYPES uses mimetypes.guess_type and fallback.
        st_txt, hdr_txt, _ = _request(self.port, "GET", "/notes.txt")
        self.assertEqual(st_txt, 200)
        self.assertEqual(hdr_txt.get("Content-Type"), "text/plain")

        st_bin, hdr_bin, _ = _request(self.port, "GET", "/blob.stepcovnetunknownext")
        self.assertEqual(st_bin, 200)
        self.assertEqual(hdr_bin.get("Content-Type"), "application/octet-stream")

        # Null byte in static path rejected with 400.
        raw_null = _raw_http_request(
            self.port,
            f"GET /bad\x00file HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n\r\n".encode(
                "latin-1"
            ),
        )
        self.assertIn(b"400 Bad Request", raw_null)

        # Index without </head> still injects token prefix cleanly.
        (self.dist / "index.html").write_text(
            "<html><body>no head</body></html>", encoding="utf-8"
        )
        st_nh, _, body_nh = _request(self.port, "GET", "/")
        self.assertEqual(st_nh, 200)
        self.assertTrue(
            body_nh.decode("utf-8").startswith("<script>window.__STEPCOVNET_TOKEN__=")
        )

        # Missing index.html -> /api/dev/stamp returns "0", SPA route returns 404.
        (self.dist / "index.html").unlink()
        st_st, _, raw_st = _request(
            self.port, "GET", "/api/dev/stamp", headers=self.tok_hdr
        )
        self.assertEqual(st_st, 200)
        self.assertEqual(json.loads(raw_st)["stamp"], "0")
        st_no_idx, _, _ = _request(self.port, "GET", "/studio")
        self.assertEqual(st_no_idx, 404)

    def test_range_header_edge_cases_and_truncation_break(self) -> None:
        empty = self.root / "empty.bin"
        empty.write_bytes(b"")
        empty_url = self.state.media.media_url(empty)
        st_empty, _, _ = _request(
            self.port, "GET", empty_url, headers={"Range": "bytes=0-0"}
        )
        self.assertEqual(st_empty, 416)

        sample = self.root / "sample.bin"
        sample.write_bytes(bytes(range(100)))
        sample_url = self.state.media.media_url(sample)

        for bad_range in ("items=0-5", "bytes=-", "bytes=-0", "bytes=50-10"):
            st_bad, _, _ = _request(
                self.port, "GET", sample_url, headers={"Range": bad_range}
            )
            self.assertEqual(st_bad, 416, msg=bad_range)

        # Suffix range returns tail bytes.
        st_suf, hdr_suf, body_suf = _request(
            self.port, "GET", sample_url, headers={"Range": "bytes=-10"}
        )
        self.assertEqual(st_suf, 206)
        self.assertEqual(body_suf, bytes(range(90, 100)))
        self.assertEqual(hdr_suf.get("Content-Range"), "bytes 90-99/100")

        # Open-ended start range returns from start to EOF.
        st_open, _, body_open = _request(
            self.port, "GET", sample_url, headers={"Range": "bytes=95-"}
        )
        self.assertEqual(st_open, 206)
        self.assertEqual(body_open, bytes(range(95, 100)))

        # Simulate file truncated between stat() and read() to hit early EOF break.
        trunc = self.root / "trunc.bin"
        trunc.write_bytes(b"x" * 200)
        trunc_url = self.state.media.media_url(trunc)
        orig_guess = self.state.media.guess_mime_type

        def _truncate_and_guess(path: pathlib.Path) -> str:
            if path == trunc.resolve():
                path.write_bytes(b"short")
            return orig_guess(path)

        with mock.patch.object(
            self.state.media,
            "guess_mime_type",
            side_effect=_truncate_and_guess,
            autospec=True,
        ):
            raw_trunc = _raw_http_request(
                self.port,
                (
                    f"GET {trunc_url} HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{self.port}\r\n"
                    "Range: bytes=0-199\r\n\r\n"
                ).encode(),
            )
        self.assertIn(b"206 Partial Content", raw_trunc)
        self.assertTrue(raw_trunc.endswith(b"short"))

    def test_post_validation_errors_not_found_and_queue_start(self) -> None:
        # GET unknown endpoint.
        st_g404, _, _ = _request(
            self.port, "GET", "/api/unknown-endpoint", headers=self.tok_hdr
        )
        self.assertEqual(st_g404, 404)

        # POST security and routing guards.
        st_phost, _, _ = _request(
            self.port,
            "POST",
            "/api/prefs",
            headers={**self.tok_hdr, "Host": "evil.example:80"},
            body={},
        )
        self.assertEqual(st_phost, 403)
        st_pnonapi, _, _ = _request(self.port, "POST", "/not-api", body={})
        self.assertEqual(st_pnonapi, 404)
        st_pnotok, _, _ = _request(self.port, "POST", "/api/prefs", body={})
        self.assertEqual(st_pnotok, 401)
        st_p404, _, _ = _request(
            self.port, "POST", "/api/unknown-post", headers=self.tok_hdr, body={}
        )
        self.assertEqual(st_p404, 404)

        # Malformed Content-Length and JSON body errors via raw HTTP.
        tok = self.server.token
        for cl_hdr, payload in (
            ("notanint", b""),
            ("-1", b""),
            (str(17 * 1024 * 1024), b""),
            ("4", b"{bad"),
            ("7", b"[1,2,3]"),
        ):
            raw_resp = _raw_http_request(
                self.port,
                (
                    f"POST /api/prefs HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{self.port}\r\n"
                    f"{desktop_api.TOKEN_HEADER}: {tok}\r\n"
                    f"Content-Length: {cl_hdr}\r\n\r\n"
                ).encode()
                + payload,
            )
            self.assertIn(b"400 Bad Request", raw_resp)

        # Missing required fields, FileNotFoundError, and chart 404s.
        audio = self.root / "song.wav"
        audio.write_bytes(b"wav")
        self.state.record_chart(
            {
                "id": "chart1",
                "title": "Song",
                "sm_path": str(self.root / "song.sm"),
                "audio_path": str(audio),
                "saved": False,
            }
        )
        error_cases = [
            ("/api/track/inspect", {"audio_path": ""}, 400),
            ("/api/track/inspect", {"audio_path": str(self.root / "missing.wav")}, 404),
            ("/api/charts/missing/polish", {}, 404),
            (
                "/api/charts/missing/save",
                {"output_dir": str(self.root / "out"), "export_song_folder": False},
                404,
            ),
            ("/api/charts/missing/open", {}, 404),
            (
                "/api/charts/missing/export-zip",
                {"dest_path": str(self.root / "x.zip")},
                404,
            ),
            ("/api/charts/chart1/export-zip", {"dest_path": ""}, 400),
            ("/api/system/reveal", {"path": ""}, 400),
            ("/api/queue/add", {"paths": "not-a-list"}, 400),
            ("/api/models/import", {"folder_path": ""}, 400),
        ]
        for ep, body, expected_status in error_cases:
            st, _, _ = _request(self.port, "POST", ep, headers=self.tok_hdr, body=body)
            self.assertEqual(st, expected_status, msg=ep)

        # Queue start runs cleanly with valid output_dir and optional settings dict.
        q_out = self.root / "q_out"
        st_qs, _, raw_qs = _request(
            self.port,
            "POST",
            "/api/queue/start",
            headers=self.tok_hdr,
            body={"output_dir": str(q_out), "settings": {"preset": "default"}},
        )
        self.assertEqual(st_qs, 200)
        self.assertIn("status", json.loads(raw_qs))
        deadline = time.monotonic() + 3.0
        while self.state.queue.is_running() and time.monotonic() < deadline:
            time.sleep(0.02)

    def test_broken_pipe_handling_in_json_and_media_streams(self) -> None:
        # Large JSON payload triggers OSError/ConnectionResetError on wfile.write.
        big_payload = {"big": "x" * (8 * 1024 * 1024)}
        with mock.patch.object(
            desktop_models,
            "get_models_overview",
            return_value=big_payload,
            autospec=True,
        ):
            _request_and_rst_after_headers(
                self.port,
                (
                    f"GET /api/models HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{self.port}\r\n"
                    f"{desktop_api.TOKEN_HEADER}: {self.server.token}\r\n\r\n"
                ).encode(),
            )

        # Large media file hits broken-pipe handlers in both 206 Range and 200 full.
        big_file = self.root / "large.bin"
        big_file.write_bytes(b"\x55" * (8 * 1024 * 1024))
        big_url = self.state.media.media_url(big_file)
        _request_and_rst_after_headers(
            self.port,
            (
                f"GET {big_url} HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{self.port}\r\n"
                "Range: bytes=0-8388607\r\n\r\n"
            ).encode(),
        )
        _request_and_rst_after_headers(
            self.port,
            (f"GET {big_url} HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n\r\n").encode(),
        )
        time.sleep(0.05)

        # Server remains healthy after client disconnects.
        st_ok, _, _ = _request(self.port, "GET", "/api/queue", headers=self.tok_hdr)
        self.assertEqual(st_ok, 200)


class DesktopApiSseStreamsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.dist = self.root / "dist"
        self.dist.mkdir()
        (self.dist / "index.html").write_text(
            "<html><head></head><body>ok</body></html>", encoding="utf-8"
        )
        self.state = _make_state(self.root)
        self.server = desktop_api.DesktopApiServer(
            self.state, ui_dist_dir=self.dist
        ).start()
        self.port = self.server.port
        self.tok = self.server.token
        self.tok_hdr = {desktop_api.TOKEN_HEADER: self.tok}

    def tearDown(self) -> None:
        self.server.stop()
        self._tmp.cleanup()

    def test_sse_404_keepalive_disconnect_and_completion_paths(self) -> None:
        # Unknown job and unknown download SSE streams return 404.
        self.assertEqual(
            _request(self.port, "GET", f"/api/jobs/missing/events?token={self.tok}")[0],
            404,
        )
        self.assertEqual(
            _request(
                self.port,
                "GET",
                f"/api/models/download/missing/events?token={self.tok}",
            )[0],
            404,
        )

        # Track unsubscribes so every disconnect branch finishes deterministically.
        count_lock = threading.Lock()
        q_rem, j_rem, dl_rem = [2], [3], [3]
        q_done, j_done, dl_done = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        orig_q_unsub = self.state.queue.unsubscribe
        orig_dl_unsub = self.state.downloads.unsubscribe
        job_queues: list[queue.Queue] = []
        dl_gate = threading.Event()

        def _dec(counter: list[int], ev: threading.Event) -> None:
            with count_lock:
                counter[0] -= 1
                if counter[0] <= 0:
                    ev.set()

        def _fake_job_sub(job_id: str) -> queue.Queue | None:
            q: queue.Queue = queue.Queue()
            q.put(("stage", {"job_id": job_id, "progress": 0.1}))
            job_queues.append(q)
            return q

        with (
            mock.patch.object(
                self.state.queue,
                "unsubscribe",
                side_effect=lambda s: (orig_q_unsub(s), _dec(q_rem, q_done)),
                autospec=True,
            ),
            mock.patch.object(
                self.state.jobs, "subscribe", side_effect=_fake_job_sub, autospec=True
            ),
            mock.patch.object(
                self.state.jobs,
                "unsubscribe",
                side_effect=lambda _jid, _s: _dec(j_rem, j_done),
                autospec=True,
            ),
            mock.patch.object(
                self.state.downloads,
                "unsubscribe",
                side_effect=lambda did, s: (
                    orig_dl_unsub(did, s),
                    _dec(dl_rem, dl_done),
                ),
                autospec=True,
            ),
            mock.patch.object(
                desktop_models.pretrained,
                "resolve_onset_model_path",
                side_effect=lambda _o: (dl_gate.wait(5.0), "onset.pt")[1],
                autospec=True,
            ),
            mock.patch.object(
                desktop_models.pretrained,
                "resolve_arrow_model_path",
                return_value="arrow.pt",
                autospec=True,
            ),
        ):
            dl_id = ""
            try:
                st_dl, _, raw_dl = _request(
                    self.port,
                    "POST",
                    "/api/models/download",
                    headers=self.tok_hdr,
                    body={"preset": "default"},
                )
                self.assertEqual(st_dl, 202)
                dl_id = json.loads(raw_dl)["download_id"]

                # Queue SSE: write failure and keepalive failure.
                q_sock_write, _ = _open_sse_and_read_first(
                    self.port, f"/api/queue/events?token={self.tok}"
                )
                _rst_close(q_sock_write)
                time.sleep(0.03)
                self.assertEqual(
                    _request(
                        self.port, "POST", "/api/queue/pause", headers=self.tok_hdr
                    )[0],
                    200,
                )
                # Open keepalive-failure socket AFTER pause broadcast so it always hits keepalive.
                q_sock_ka, _ = _open_sse_and_read_first(
                    self.port, f"/api/queue/events?token={self.tok}"
                )
                _rst_close(q_sock_ka)

                # Job SSE: write failure, keepalive failure, keepalive ok + None sentinel.
                j_sock_write, _ = _open_sse_and_read_first(
                    self.port, f"/api/jobs/live-job/events?token={self.tok}"
                )
                j_sock_ka_fail, _ = _open_sse_and_read_first(
                    self.port, f"/api/jobs/live-job/events?token={self.tok}"
                )
                j_sock_ka_ok, _ = _open_sse_and_read_first(
                    self.port, f"/api/jobs/live-job/events?token={self.tok}"
                )
                _rst_close(j_sock_write)
                _rst_close(j_sock_ka_fail)
                time.sleep(0.03)
                job_queues[0].put(("stage", {"job_id": "live-job", "progress": 0.5}))

                # Download SSE: keepalive failure, write failure, keepalive ok + done.
                dl_ep = f"/api/models/download/{dl_id}/events?token={self.tok}"
                dl_sock_ka_fail, _ = _open_sse_and_read_first(self.port, dl_ep)
                dl_sock_write_fail, _ = _open_sse_and_read_first(self.port, dl_ep)
                dl_sock_ok, _ = _open_sse_and_read_first(self.port, dl_ep)
                _rst_close(dl_sock_ka_fail)

                j_sock_ka_ok.settimeout(3.0)
                dl_sock_ok.settimeout(3.0)
                self.assertIn(b": keepalive", j_sock_ka_ok.recv(1024))
                self.assertIn(b": keepalive", dl_sock_ok.recv(1024))

                job_queues[2].put(None)
                j_sock_ka_ok.close()

                _rst_close(dl_sock_write_fail)
                time.sleep(0.03)
                dl_gate.set()
                chunks: list[bytes] = []
                while data := dl_sock_ok.recv(4096):
                    chunks.append(data)
                dl_sock_ok.close()
                self.assertIn(b'"status":"done"', b"".join(chunks))

                self.assertTrue(q_done.wait(3.0))
                self.assertTrue(j_done.wait(3.0))
                self.assertTrue(dl_done.wait(3.0))
            finally:
                dl_gate.set()
                _wait_download_done(self.state.downloads, dl_id)

    def test_sse_streams_exit_cleanly_when_server_stops(self) -> None:
        srv_state = _make_state(self.root / "stop_case")
        srv = desktop_api.DesktopApiServer(srv_state, ui_dist_dir=self.dist).start()
        tok = srv.token
        port = srv.port

        q_done = threading.Event()
        j_done = threading.Event()
        dl_done = threading.Event()
        dl_gate = threading.Event()

        orig_q_unsub = srv_state.queue.unsubscribe
        orig_dl_unsub = srv_state.downloads.unsubscribe

        def _q_unsub(sub: queue.Queue) -> None:
            orig_q_unsub(sub)
            q_done.set()

        def _j_sub(job_id: str) -> queue.Queue | None:
            q: queue.Queue = queue.Queue()
            q.put(("stage", {"job_id": job_id, "progress": 0.1}))
            return q

        def _j_unsub(_job_id: str, _sub: queue.Queue) -> None:
            j_done.set()

        def _dl_unsub(dl_id: str, sub: queue.Queue) -> None:
            orig_dl_unsub(dl_id, sub)
            dl_done.set()

        def _gated_onset(_override: str | None) -> str:
            dl_gate.wait(5.0)
            return "onset.pt"

        sockets: list[socket.socket] = []
        try:
            with (
                mock.patch.object(
                    srv_state.queue, "unsubscribe", side_effect=_q_unsub, autospec=True
                ),
                mock.patch.object(
                    srv_state.jobs, "subscribe", side_effect=_j_sub, autospec=True
                ),
                mock.patch.object(
                    srv_state.jobs, "unsubscribe", side_effect=_j_unsub, autospec=True
                ),
                mock.patch.object(
                    srv_state.downloads,
                    "unsubscribe",
                    side_effect=_dl_unsub,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.pretrained,
                    "resolve_onset_model_path",
                    side_effect=_gated_onset,
                    autospec=True,
                ),
                mock.patch.object(
                    desktop_models.pretrained,
                    "resolve_arrow_model_path",
                    return_value="arrow.pt",
                    autospec=True,
                ),
            ):
                dl_id = ""
                try:
                    st_dl, _, raw_dl = _request(
                        port,
                        "POST",
                        "/api/models/download",
                        headers={desktop_api.TOKEN_HEADER: tok},
                        body={"preset": "default"},
                    )
                    self.assertEqual(st_dl, 202)
                    dl_id = json.loads(raw_dl)["download_id"]

                    for ep in (
                        f"/api/queue/events?token={tok}",
                        f"/api/jobs/j1/events?token={tok}",
                        f"/api/models/download/{dl_id}/events?token={tok}",
                    ):
                        sock, _ = _open_sse_and_read_first(port, ep)
                        sockets.append(sock)

                    # Wait for at least one keepalive on queue SSE so queue keepalive-True is covered.
                    sockets[0].settimeout(3.0)
                    self.assertIn(b": keepalive", sockets[0].recv(1024))

                    # Stopping the server sets stop_event; all 3 SSE loops exit cleanly on next tick.
                    srv.stop()
                    self.assertTrue(q_done.wait(3.0))
                    self.assertTrue(j_done.wait(3.0))
                    self.assertTrue(dl_done.wait(3.0))
                finally:
                    # Release and join background download while pretrained mocks are still active.
                    dl_gate.set()
                    _wait_download_done(srv_state.downloads, dl_id)
        finally:
            for s in sockets:
                s.close()
            srv.stop()

    def test_models_acceleration_post_and_sse_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            dist = tmp_p / "dist"
            dist.mkdir()
            (dist / "index.html").write_text("<html></html>", encoding="utf-8")
            state = desktop_state.DesktopState(
                app_root=tmp_p, cache_dir=tmp_p / "cache", token="tok-accel"
            )
            srv = desktop_api.DesktopApiServer(
                state=state, ui_dist_dir=dist, token="tok-accel"
            )
            srv.start()
            try:
                port = srv.port
                tok = "tok-accel"
                # Invalid backend returns 400.
                st_bad, _, _ = _request(
                    port,
                    "POST",
                    "/api/models/acceleration",
                    headers={desktop_api.TOKEN_HEADER: tok},
                    body={"backend": "tpu"},
                )
                self.assertEqual(st_bad, 400)

                # Unknown op_id SSE returns 404.
                st_404, _, _ = _request(
                    port,
                    "GET",
                    f"/api/models/acceleration/missing/events?token={tok}",
                )
                self.assertEqual(st_404, 404)

                # Valid acceleration switch streams SSE frame cleanly.
                fake_snap = {
                    "op_id": "op123",
                    "backend": "cuda",
                    "status": "relaunching",
                    "relaunching": True,
                    "restart_required": False,
                    "progress": 0.15,
                    "message": "Switching",
                    "error": None,
                }
                q: queue.Queue[dict[str, object] | None] = queue.Queue()
                q.put(fake_snap)
                q.put(None)
                with (
                    mock.patch.object(
                        state.accel, "start", return_value=fake_snap, autospec=True
                    ),
                    mock.patch.object(
                        state.accel, "subscribe", return_value=q, autospec=True
                    ),
                    mock.patch.object(state.accel, "unsubscribe", autospec=True),
                ):
                    st_ok, _, raw_ok = _request(
                        port,
                        "POST",
                        "/api/models/acceleration",
                        headers={desktop_api.TOKEN_HEADER: tok},
                        body={"backend": "cuda"},
                    )
                    self.assertEqual(st_ok, 202)
                    self.assertEqual(json.loads(raw_ok)["op_id"], "op123")

                    st_ev, _, raw_ev = _request(
                        port,
                        "GET",
                        f"/api/models/acceleration/op123/events?token={tok}",
                    )
                    self.assertEqual(st_ev, 200)
                    self.assertIn(b"event: acceleration", raw_ev)
                    self.assertIn(b"relaunching", raw_ev)

                # Heartbeat keepalive, client disconnect on SSE write, and stop_event exit.
                q_hb: queue.Queue[dict[str, object] | None] = queue.Queue()
                q_hb.put(fake_snap)
                hb_unsub = threading.Event()

                def _hb_unsub(_op: str, _sub: queue.Queue) -> None:
                    hb_unsub.set()

                with (
                    mock.patch.object(
                        state.accel, "subscribe", return_value=q_hb, autospec=True
                    ),
                    mock.patch.object(
                        state.accel,
                        "unsubscribe",
                        side_effect=_hb_unsub,
                        autospec=True,
                    ),
                ):
                    sock_hb, first = _open_sse_and_read_first(
                        port, f"/api/models/acceleration/op123/events?token={tok}"
                    )
                    self.assertIn(b"event: acceleration", first)
                    sock_hb.settimeout(3.0)
                    self.assertIn(b": keepalive", sock_hb.recv(1024))
                    # Close client socket so next keepalive write fails cleanly.
                    sock_hb.close()
                    self.assertTrue(hb_unsub.wait(3.0))

                # Server stop exits live acceleration SSE loop cleanly.
                q_stop: queue.Queue[dict[str, object] | None] = queue.Queue()
                q_stop.put(fake_snap)
                stop_unsub = threading.Event()
                with (
                    mock.patch.object(
                        state.accel, "subscribe", return_value=q_stop, autospec=True
                    ),
                    mock.patch.object(
                        state.accel,
                        "unsubscribe",
                        side_effect=lambda *_a: stop_unsub.set(),
                        autospec=True,
                    ),
                ):
                    sock_stop, _ = _open_sse_and_read_first(
                        port, f"/api/models/acceleration/op123/events?token={tok}"
                    )
                    try:
                        srv.stop()
                        self.assertTrue(stop_unsub.wait(3.0))
                    finally:
                        sock_stop.close()

                # Cover _write_sse returning False on immediate client drop.
                srv2 = desktop_api.DesktopApiServer(
                    state=state, ui_dist_dir=dist, token="tok-accel"
                ).start()
                try:
                    q_drop: queue.Queue[dict[str, object] | None] = queue.Queue()
                    drop_unsub = threading.Event()
                    with (
                        mock.patch.object(
                            state.accel, "subscribe", return_value=q_drop, autospec=True
                        ),
                        mock.patch.object(
                            state.accel,
                            "unsubscribe",
                            side_effect=lambda *_a: drop_unsub.set(),
                            autospec=True,
                        ),
                    ):
                        q_drop.put(fake_snap)
                        s_drop, _ = _open_sse_and_read_first(
                            srv2.port,
                            f"/api/models/acceleration/op123/events?token={tok}",
                        )
                        s_drop.close()
                        for _ in range(8):
                            q_drop.put(fake_snap)
                        self.assertTrue(drop_unsub.wait(3.0))
                finally:
                    srv2.stop()
            finally:
                srv.stop()


if __name__ == "__main__":
    unittest.main()
