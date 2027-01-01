import base64
import http.server
import json
import os
import pathlib
import tempfile
import threading
import unittest
import wave
from unittest import mock

from stepcovnet.desktop import online_jobs

_TINY_PNG = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
_SAMPLE_SM = (
    "#TITLE:RawCloud;\n"
    "#ARTIST:CloudArtist;\n"
    "#SUBTITLE:;\n"
    "#GENRE:Synthwave;\n"
    "#CREDIT:StepCOVNet;\n"
    "#MUSIC:old.mp3;\n"
    "#OFFSET:-0.050;\n"
    "#SAMPLESTART:10.0;\n"
    "#SAMPLELENGTH:15.0;\n"
    "#BPMS:0.000=140.000;\n"
    "#NOTES:\n"
    "     dance-single:\n"
    "     StepCOVNet:\n"
    "     Hard:\n"
    "     8:\n"
    "     0,0,0,0,0:\n"
    "1000\n0100\n0010\n0001\n;\n"
)


def _write_wav(path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"\x00\x00" * 800)


class _CloudStubState:
    def __init__(self) -> None:
        self.create_status: int = 202
        self.create_body: object = {"job_id": "job_cloud_01"}
        self.poll_responses: list[tuple[int, object]] = []
        self.create_headers: dict[str, str] = {}
        self.poll_calls: int = 0


def _start_cloud_stub(
    stub: _CloudStubState,
) -> tuple[http.server.ThreadingHTTPServer, str]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            del format, args

        def _write(self, status: int, payload: object) -> None:
            raw = (
                payload.encode("utf-8")
                if isinstance(payload, str)
                else json.dumps(payload).encode("utf-8")
            )
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(length)
            stub.create_headers = {k.lower(): v for k, v in self.headers.items()}
            self._write(stub.create_status, stub.create_body)

        def do_GET(self) -> None:  # noqa: N802
            idx = stub.poll_calls
            stub.poll_calls += 1
            if idx < len(stub.poll_responses):
                st, body = stub.poll_responses[idx]
            else:
                st, body = 200, {"status": "running", "stage": 1}
            self._write(st, body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(
        target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


class OnlineJobsTest(unittest.TestCase):
    def test_resolve_cloud_api_url_validation(self) -> None:
        self.assertEqual(
            online_jobs.resolve_cloud_api_url("https://stepcov.net/"),
            "https://stepcov.net",
        )
        self.assertEqual(
            online_jobs.resolve_cloud_api_url("http://127.0.0.1:8787/"),
            "http://127.0.0.1:8787",
        )
        self.assertEqual(
            online_jobs.resolve_cloud_api_url("http://localhost:8787"),
            "http://localhost:8787",
        )
        with mock.patch.dict(
            os.environ,
            {online_jobs.CLOUD_API_URL_ENV_VAR: "https://custom.stepcov.net/"},
        ):
            self.assertEqual(
                online_jobs.resolve_cloud_api_url(), "https://custom.stepcov.net"
            )
        self.assertEqual(
            online_jobs.resolve_cloud_api_url(""),
            online_jobs.DEFAULT_CLOUD_API_URL,
        )
        for bad in (
            "http://example.com",
            "ftp://stepcov.net",
            "file:///etc/passwd",
        ):
            with self.assertRaises(ValueError):
                online_jobs.resolve_cloud_api_url(bad)

    def test_execute_online_generation_end_to_end_folder_and_standalone(self) -> None:
        stub = _CloudStubState()
        stub.poll_responses = [
            (502, {"error": "Transient gateway error"}),
            (200, {"status": "running", "stage": 2, "bpm": 140.0}),
            (
                200,
                {
                    "status": "completed",
                    "title": "Cloud Song",
                    "bpm": 140.0,
                    "sm_text": _SAMPLE_SM,
                    "banner_b64": _TINY_PNG,
                    "background_b64": _TINY_PNG,
                    "jacket_b64": _TINY_PNG,
                    "jacket_filename": "cover.jpg",
                },
            ),
        ]
        srv, base_url = _start_cloud_stub(stub)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = pathlib.Path(tmp)
                audio = tmp_p / "input.wav"
                _write_wav(audio)
                out_dir = tmp_p / "out"
                stages: list[tuple[str, float, str, float | None]] = []

                chart = online_jobs.execute_online_generation(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={"run_mode": "online", "export_song_folder": True},
                    cancel_event=threading.Event(),
                    on_stage=lambda s, p, m, b: stages.append((s, p, m, b)),
                    register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                    turnstile_token="ts-tok-123",
                    title="My Cloud Song",
                    artist="My Artist",
                    subtitle="Remix",
                    pack_name="Cloud Pack",
                    cloud_api_url=base_url,
                    poll_interval_sec=0.0,
                    max_poll_attempts=10,
                )
                self.assertEqual(stub.create_headers["x-turnstile-token"], "ts-tok-123")
                self.assertEqual(chart["preset"], "online")
                self.assertEqual(chart["title"], "Cloud Song")
                self.assertEqual(chart["artist"], "My Artist")
                self.assertEqual(chart["subtitle"], "Remix")
                self.assertEqual(chart["bpm"], 140.0)
                self.assertTrue(chart["saved"])
                self.assertTrue(pathlib.Path(chart["sm_path"]).is_file())
                self.assertTrue(pathlib.Path(chart["song_dir"]).is_dir())
                self.assertEqual(chart["banner_url"], "/api/media/banner.png")
                self.assertEqual(chart["bg_url"], "/api/media/background.png")
                self.assertEqual(chart["cover_url"], "/api/media/jacket.jpg")
                self.assertIn("#JACKET:jacket.jpg;", chart["sm_text"])
                self.assertIn("#MUSIC:input.wav;", chart["sm_text"])
                self.assertTrue(any(s[0] == "stage1" and s[3] == 140.0 for s in stages))

                # Preview staging (blank output_dir) + standalone .sm export + fallback MIME/art.
                stub2 = _CloudStubState()
                stub2.poll_responses = [
                    (
                        200,
                        {
                            "status": "completed",
                            "sm_text": _SAMPLE_SM,
                            "banner_b64": "!!!not-base64!!!",
                            "jacket_b64": _TINY_PNG,
                            "jacket_filename": "evil.exe",
                        },
                    )
                ]
                srv2, base_url2 = _start_cloud_stub(stub2)
                try:
                    preview_dir = tmp_p / "previews"
                    prev_chart = online_jobs.execute_online_generation(
                        audio_path=str(audio),
                        output_dir="",
                        settings={"run_mode": "online"},
                        cancel_event=threading.Event(),
                        on_stage=lambda *_: None,
                        register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                        turnstile_token="ts-tok-456",
                        preview_dir=preview_dir,
                        cloud_api_url=base_url2,
                        poll_interval_sec=0.0,
                        max_poll_attempts=5,
                    )
                    self.assertFalse(prev_chart["saved"])
                    self.assertEqual(prev_chart["banner_url"], "")
                    self.assertEqual(prev_chart["cover_url"], "/api/media/jacket.png")
                    self.assertEqual(prev_chart["bpm"], 140.0)

                    # Re-exporting into the same song_dir skips self-copy cleanly
                    # and auto-generates a 512x512 fallback jacket when pack_art is installed.
                    stub2.poll_calls = 0
                    stub2.poll_responses = [
                        (
                            200,
                            {
                                "status": "completed",
                                "sm_text": _SAMPLE_SM,
                            },
                        )
                    ]
                    inplace_dir = tmp_p / "inplace"
                    inplace_audio = inplace_dir / "InPlace" / "track.wav"
                    _write_wav(inplace_audio)
                    inplace_chart = online_jobs.execute_online_generation(
                        audio_path=str(inplace_audio),
                        output_dir=str(inplace_dir),
                        settings={"run_mode": "online", "export_song_folder": True},
                        cancel_event=threading.Event(),
                        on_stage=lambda *_: None,
                        register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                        turnstile_token="ts-tok-555",
                        title="InPlace",
                        cloud_api_url=base_url2,
                        poll_interval_sec=0.0,
                        max_poll_attempts=5,
                    )
                    self.assertEqual(
                        pathlib.Path(inplace_chart["audio_path"]).resolve(),
                        inplace_audio.resolve(),
                    )
                    self.assertEqual(
                        inplace_chart["cover_url"], "/api/media/jacket.png"
                    )
                    self.assertIn("#JACKET:jacket.png;", inplace_chart["sm_text"])
                    self.assertTrue(
                        (inplace_dir / "InPlace" / "jacket.png")
                        .read_bytes()
                        .startswith(b"\x89PNG")
                    )

                    # Thin desktop-online runtime without pack_art/numpy degrades cleanly.
                    stub2.poll_calls = 0
                    real_import = online_jobs.desktop_online_art.importlib.import_module

                    def _import_without_pack_art(name: str, *args: object) -> object:
                        if name == "stepcovnet.generator.pack_art":
                            raise ImportError("numpy not installed in thin runtime")
                        return real_import(name, *args)  # type: ignore[arg-type]

                    with mock.patch.object(
                        online_jobs.desktop_online_art.importlib,
                        "import_module",
                        side_effect=_import_without_pack_art,
                        autospec=True,
                    ):
                        thin_chart = online_jobs.execute_online_generation(
                            audio_path=str(audio),
                            output_dir=str(tmp_p / "thin_no_pack_art"),
                            settings={"run_mode": "online", "export_song_folder": True},
                            cancel_event=threading.Event(),
                            on_stage=lambda *_: None,
                            register_media=lambda p: (
                                f"/api/media/{pathlib.Path(p).name}"
                            ),
                            turnstile_token="ts-tok-555b",
                            title="ThinNoArt",
                            cloud_api_url=base_url2,
                            poll_interval_sec=0.0,
                            max_poll_attempts=5,
                        )
                    self.assertEqual(thin_chart["cover_url"], "")

                    # Explicitly invalid jacket_b64 is rejected without invoking fallback.
                    stub2.poll_calls = 0
                    stub2.poll_responses = [
                        (
                            200,
                            {
                                "status": "completed",
                                "sm_text": _SAMPLE_SM,
                                "jacket_b64": "!!!bad-b64!!!",
                            },
                        )
                    ]
                    bad_jk_chart = online_jobs.execute_online_generation(
                        audio_path=str(audio),
                        output_dir=str(tmp_p / "bad_jacket_b64"),
                        settings={"run_mode": "online", "export_song_folder": True},
                        cancel_event=threading.Event(),
                        on_stage=lambda *_: None,
                        register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                        turnstile_token="ts-tok-555c",
                        title="BadJacket",
                        cloud_api_url=base_url2,
                        poll_interval_sec=0.0,
                        max_poll_attempts=5,
                    )
                    self.assertEqual(bad_jk_chart["cover_url"], "")

                    # Completed response with jacket_b64 and omitted jacket_filename defaults to jacket.png.
                    stub2.poll_calls = 0
                    stub2.poll_responses = [
                        (
                            200,
                            {
                                "status": "completed",
                                "sm_text": _SAMPLE_SM,
                                "jacket_b64": _TINY_PNG,
                            },
                        )
                    ]
                    no_name_chart = online_jobs.execute_online_generation(
                        audio_path=str(audio),
                        output_dir=str(tmp_p / "no_jacket_name"),
                        settings={"run_mode": "online", "export_song_folder": True},
                        cancel_event=threading.Event(),
                        on_stage=lambda *_: None,
                        register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                        turnstile_token="ts-tok-556",
                        cloud_api_url=base_url2,
                        poll_interval_sec=0.0,
                        max_poll_attempts=5,
                    )
                    self.assertEqual(
                        no_name_chart["cover_url"], "/api/media/jacket.png"
                    )

                    stub2.poll_calls = 0
                    flat_audio = tmp_p / "custom.bin"
                    flat_audio.write_bytes(b"RIFFdata")
                    flat_chart = online_jobs.execute_online_generation(
                        audio_path=str(flat_audio),
                        output_dir=str(tmp_p / "flat_out"),
                        settings={"run_mode": "online", "export_song_folder": False},
                        cancel_event=threading.Event(),
                        on_stage=lambda *_: None,
                        register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                        turnstile_token="ts-tok-789",
                        cloud_api_url=base_url2,
                        poll_interval_sec=0.0,
                        max_poll_attempts=5,
                    )
                    self.assertEqual(flat_chart["song_dir"], "")
                    self.assertTrue(flat_chart["sm_path"].endswith(".sm"))
                finally:
                    srv2.shutdown()
                    srv2.server_close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_execute_online_generation_validation_errors_and_cancellation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            # Missing audio file.
            with self.assertRaises(FileNotFoundError):
                online_jobs.execute_online_generation(
                    audio_path=str(tmp_p / "nope.wav"),
                    output_dir=str(tmp_p),
                    settings={"run_mode": "online"},
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=str,
                    turnstile_token="tok",
                    cloud_api_url="http://127.0.0.1:9",
                )

            # Empty audio file.
            empty = tmp_p / "empty.wav"
            empty.write_bytes(b"")
            with self.assertRaises(ValueError):
                online_jobs.execute_online_generation(
                    audio_path=str(empty),
                    output_dir=str(tmp_p),
                    settings={"run_mode": "online"},
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=str,
                    turnstile_token="tok",
                    cloud_api_url="http://127.0.0.1:9",
                )

            # Oversized audio file (> 25 MB).
            audio = tmp_p / "ok.wav"
            _write_wav(audio)
            with (
                mock.patch.object(online_jobs, "ONLINE_MAX_AUDIO_BYTES", 4),
                self.assertRaisesRegex(ValueError, "25 MB"),
            ):
                online_jobs.execute_online_generation(
                    audio_path=str(audio),
                    output_dir=str(tmp_p),
                    settings={"run_mode": "online"},
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=str,
                    turnstile_token="tok",
                    cloud_api_url="http://127.0.0.1:9",
                )

            # Audio track longer than 6 minutes is rejected before upload (WAV & compressed formats).
            with (
                mock.patch.object(online_jobs, "ONLINE_MAX_DURATION_SEC", 0.01),
                self.assertRaisesRegex(ValueError, "6-minute"),
            ):
                online_jobs.execute_online_generation(
                    audio_path=str(audio),
                    output_dir=str(tmp_p),
                    settings={"run_mode": "online"},
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=str,
                    turnstile_token="tok",
                    cloud_api_url="http://127.0.0.1:9",
                )
            long_mp3 = tmp_p / "marathon.mp3"
            long_mp3.write_bytes(b"ID3" + b"\x00" * 64)
            with (
                mock.patch.object(
                    online_jobs.desktop_sm,
                    "probe_audio_info",
                    return_value=(420.0, 44100, 2, "MP3"),
                    autospec=True,
                ),
                self.assertRaisesRegex(ValueError, "6-minute"),
            ):
                online_jobs.execute_online_generation(
                    audio_path=str(long_mp3),
                    output_dir=str(tmp_p),
                    settings={"run_mode": "online"},
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=str,
                    turnstile_token="tok",
                    cloud_api_url="http://127.0.0.1:9",
                )

            # Missing turnstile token & missing output_dir/preview_dir.
            with self.assertRaisesRegex(ValueError, "verification"):
                online_jobs.execute_online_generation(
                    audio_path=str(audio),
                    output_dir=str(tmp_p),
                    settings={"run_mode": "online"},
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=str,
                    turnstile_token="",
                    cloud_api_url="http://127.0.0.1:9",
                )
            with self.assertRaisesRegex(ValueError, "output folder"):
                online_jobs.execute_online_generation(
                    audio_path=str(audio),
                    output_dir="",
                    settings={"run_mode": "online"},
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=str,
                    turnstile_token="tok",
                    preview_dir=None,
                    cloud_api_url="http://127.0.0.1:9",
                )

            # Immediate cancellation before upload.
            ev = threading.Event()
            ev.set()
            with self.assertRaises(online_jobs.OnlineJobCancelledError):
                online_jobs.execute_online_generation(
                    audio_path=str(audio),
                    output_dir=str(tmp_p),
                    settings={"run_mode": "online"},
                    cancel_event=ev,
                    on_stage=lambda *_: None,
                    register_media=str,
                    turnstile_token="tok",
                    cloud_api_url="http://127.0.0.1:9",
                )

            # Network error (closed loopback port).
            with self.assertRaisesRegex(RuntimeError, "Could not reach"):
                online_jobs.execute_online_generation(
                    audio_path=str(audio),
                    output_dir=str(tmp_p),
                    settings={"run_mode": "online"},
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=str,
                    turnstile_token="tok",
                    cloud_api_url="http://127.0.0.1:1",
                )

            # HTTP status error mappings + malformed JSON + failed/timeout/empty sm.
            for code, body, expected_msg in (
                (403, "not-json", "Security verification failed"),
                (413, "not-json", "25 MB"),
                (429, "not-json", "quota"),
                (503, "not-json", "unavailable"),
                (500, "not-json", "HTTP 500"),
                (400, ["list-err"], "HTTP 400"),
                (429, {"error": "Custom quota msg"}, "Custom quota msg"),
                (200, "not-json", "unexpected response"),
                (200, ["not-a-dict"], "unexpected response"),
                (202, {"job_id": "bad!"}, "valid job ID"),
            ):
                stub = _CloudStubState()
                stub.create_status = code
                stub.create_body = body
                srv, url = _start_cloud_stub(stub)
                try:
                    with self.assertRaisesRegex(RuntimeError, expected_msg):
                        online_jobs.execute_online_generation(
                            audio_path=str(audio),
                            output_dir=str(tmp_p),
                            settings={"run_mode": "online"},
                            cancel_event=threading.Event(),
                            on_stage=lambda *_: None,
                            register_media=str,
                            turnstile_token="tok",
                            cloud_api_url=url,
                            poll_interval_sec=0.0,
                        )
                finally:
                    srv.shutdown()
                    srv.server_close()

            # Poll errors: failed status, empty sm, 404, repeated 502, timeout, mid-poll cancel.
            for responses, max_polls, expected_msg in (
                ([(200, {"status": "failed", "error": "GPU OOM"})], 2, "GPU OOM"),
                ([(200, {"status": "completed", "sm_text": ""})], 2, "empty chart"),
                ([(404, {"error": "Job not found"})], 2, "Job not found"),
                ([(502, "bad"), (502, "bad"), (502, "bad")], 5, "HTTP 502"),
                ([(200, {"status": "running", "stage": 99})], 1, "timed out"),
            ):
                stub = _CloudStubState()
                stub.poll_responses = responses
                srv, url = _start_cloud_stub(stub)
                try:
                    with self.assertRaisesRegex(RuntimeError, expected_msg):
                        online_jobs.execute_online_generation(
                            audio_path=str(audio),
                            output_dir=str(tmp_p),
                            settings={"run_mode": "online"},
                            cancel_event=threading.Event(),
                            on_stage=lambda *_: None,
                            register_media=str,
                            turnstile_token="tok",
                            cloud_api_url=url,
                            poll_interval_sec=0.0,
                            max_poll_attempts=max_polls,
                        )
                finally:
                    srv.shutdown()
                    srv.server_close()

            # Cancellation during poll wait.
            stub_c = _CloudStubState()
            stub_c.poll_responses = [(200, {"status": "running", "stage": True})]
            srv_c, url_c = _start_cloud_stub(stub_c)
            cancel_timer = None
            try:
                cancel_mid = threading.Event()
                cancel_timer = threading.Timer(0.05, cancel_mid.set)
                cancel_timer.start()
                with self.assertRaises(online_jobs.OnlineJobCancelledError):
                    online_jobs.execute_online_generation(
                        audio_path=str(audio),
                        output_dir=str(tmp_p),
                        settings={"run_mode": "online"},
                        cancel_event=cancel_mid,
                        on_stage=lambda *_: None,
                        register_media=str,
                        turnstile_token="tok",
                        cloud_api_url=url_c,
                        poll_interval_sec=2.0,
                        max_poll_attempts=2,
                    )
            finally:
                if cancel_timer is not None:
                    cancel_timer.cancel()
                    cancel_timer.join(timeout=1.0)
                srv_c.shutdown()
                srv_c.server_close()

            # HTTP 302 redirect is rejected cleanly without following redirects.
            class _RedirectHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                    return

                def do_POST(self) -> None:  # noqa: N802
                    self.send_response(302)
                    self.send_header("Location", "http://127.0.0.1:1/hijack")
                    self.end_headers()

            redir_srv = http.server.ThreadingHTTPServer(
                ("127.0.0.1", 0), _RedirectHandler
            )
            threading.Thread(
                target=redir_srv.serve_forever,
                kwargs={"poll_interval": 0.01},
                daemon=True,
            ).start()
            try:
                with self.assertRaisesRegex(RuntimeError, "HTTP 302"):
                    online_jobs.execute_online_generation(
                        audio_path=str(audio),
                        output_dir=str(tmp_p),
                        settings={"run_mode": "online"},
                        cancel_event=threading.Event(),
                        on_stage=lambda *_: None,
                        register_media=str,
                        turnstile_token="tok",
                        cloud_api_url=f"http://127.0.0.1:{redir_srv.server_port}",
                        poll_interval_sec=0.0,
                    )
            finally:
                redir_srv.shutdown()
                redir_srv.server_close()

            # Oversized JSON response is rejected cleanly.
            stub_big = _CloudStubState()
            stub_big.create_body = {"job_id": "job_ok_1234", "pad": "x" * 200}
            srv_big, url_big = _start_cloud_stub(stub_big)
            try:
                with (
                    mock.patch.object(online_jobs, "ONLINE_MAX_RESPONSE_BYTES", 32),
                    self.assertRaisesRegex(RuntimeError, "maximum allowed size"),
                ):
                    online_jobs.execute_online_generation(
                        audio_path=str(audio),
                        output_dir=str(tmp_p),
                        settings={"run_mode": "online"},
                        cancel_event=threading.Event(),
                        on_stage=lambda *_: None,
                        register_media=str,
                        turnstile_token="tok",
                        cloud_api_url=url_big,
                        poll_interval_sec=0.0,
                    )
            finally:
                srv_big.shutdown()
                srv_big.server_close()

            # Oversized artwork b64 is ignored safely; pre-existing symlink is rejected;
            # atomic write cleans up temp file if os.replace fails.
            stub_art = _CloudStubState()
            stub_art.poll_responses = [
                (200, {"status": "running", "stage": True}),
                (
                    200,
                    {
                        "status": "completed",
                        "sm_text": _SAMPLE_SM,
                        "banner_b64": "A" * 64,
                    },
                ),
            ]
            srv_art, url_art = _start_cloud_stub(stub_art)
            try:
                with mock.patch.object(online_jobs, "ONLINE_MAX_ART_B64_CHARS", 16):
                    art_chart = online_jobs.execute_online_generation(
                        audio_path=str(audio),
                        output_dir=str(tmp_p / "art_cap"),
                        settings={"run_mode": "online"},
                        cancel_event=threading.Event(),
                        on_stage=lambda *_: None,
                        register_media=str,
                        turnstile_token="tok",
                        cloud_api_url=url_art,
                        poll_interval_sec=0.0,
                    )
                self.assertEqual(art_chart["banner_url"], "")

                sym_out = tmp_p / "sym_out"
                sym_dir = sym_out / "ok"
                sym_dir.mkdir(parents=True)
                (sym_dir / "ok.wav").symlink_to(audio)
                stub_art.poll_calls = 1
                with self.assertRaisesRegex(ValueError, "symlinked"):
                    online_jobs.execute_online_generation(
                        audio_path=str(audio),
                        output_dir=str(sym_out),
                        settings={"run_mode": "online"},
                        cancel_event=threading.Event(),
                        on_stage=lambda *_: None,
                        register_media=str,
                        turnstile_token="tok",
                        cloud_api_url=url_art,
                        poll_interval_sec=0.0,
                    )

                stub_art.poll_calls = 1
                with (
                    mock.patch.object(
                        pathlib.Path,
                        "replace",
                        side_effect=OSError("disk full"),
                        autospec=True,
                    ),
                    self.assertRaisesRegex(OSError, "disk full"),
                ):
                    online_jobs.execute_online_generation(
                        audio_path=str(audio),
                        output_dir=str(tmp_p / "replace_fail"),
                        settings={"run_mode": "online"},
                        cancel_event=threading.Event(),
                        on_stage=lambda *_: None,
                        register_media=str,
                        turnstile_token="tok",
                        cloud_api_url=url_art,
                        poll_interval_sec=0.0,
                    )
            finally:
                srv_art.shutdown()
                srv_art.server_close()

            # Repeated TimeoutError / HTTPException during polling fails with connection-lost error.
            stub_net = _CloudStubState()
            srv_net, url_net = _start_cloud_stub(stub_net)
            real_open = online_jobs.urllib.request.OpenerDirector.open

            def _drop_on_poll(
                self_op: object, req: object, *args: object, **kwargs: object
            ) -> object:
                if getattr(req, "get_method", lambda: "")() == "GET":
                    raise TimeoutError("read timed out")
                return real_open(self_op, req, *args, **kwargs)  # type: ignore[arg-type]

            try:
                with (
                    mock.patch.object(
                        online_jobs.urllib.request.OpenerDirector,
                        "open",
                        autospec=True,
                        side_effect=_drop_on_poll,
                    ),
                    self.assertRaisesRegex(RuntimeError, "Lost connection"),
                ):
                    online_jobs.execute_online_generation(
                        audio_path=str(audio),
                        output_dir=str(tmp_p),
                        settings={"run_mode": "online"},
                        cancel_event=threading.Event(),
                        on_stage=lambda *_: None,
                        register_media=str,
                        turnstile_token="tok",
                        cloud_api_url=url_net,
                        poll_interval_sec=0.0,
                        max_poll_attempts=5,
                    )
            finally:
                srv_net.shutdown()
                srv_net.server_close()

    def test_execute_online_generation_filters_selected_difficulties(self) -> None:
        multi_sm = (
            "#TITLE:MultiDiff;\n"
            "#BPMS:0.000=140.000;\n"
            "#NOTES:\n"
            "     dance-single:\n"
            "     StepCOVNet:\n"
            "     Easy:\n"
            "     3:\n"
            "     0,0,0,0,0:\n"
            "1000\n0000\n0010\n0000\n;\n"
            "#NOTES:\n"
            "     dance-single:\n"
            "     StepCOVNet:\n"
            "     Hard:\n"
            "     8:\n"
            "     0,0,0,0,0:\n"
            "1000\n0100\n0010\n0001\n;\n"
            "#NOTES:\n"
            "     dance-single:\n"
            "     StepCOVNet:\n"
            "     Challenge:\n"
            "     10:\n"
            "     0,0,0,0,0:\n"
            "1100\n0011\n1001\n0110\n;\n"
        )
        stub = _CloudStubState()
        stub.poll_responses = [
            (
                200,
                {
                    "status": "completed",
                    "title": "MultiDiff",
                    "bpm": 140.0,
                    "sm_text": multi_sm,
                },
            )
        ]
        srv, base_url = _start_cloud_stub(stub)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = pathlib.Path(tmp)
                audio = tmp_p / "input.wav"
                _write_wav(audio)
                out_dir = tmp_p / "out"
                chart = online_jobs.execute_online_generation(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={
                        "run_mode": "online",
                        "difficulties": ["Hard", "Challenge"],
                        "export_song_folder": True,
                    },
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=str,
                    turnstile_token="tok",
                    cloud_api_url=base_url,
                    poll_interval_sec=0.0,
                )
                diff_names = [d["name"] for d in chart["difficulties"]]
                self.assertEqual(diff_names, ["Hard", "Challenge"])
                saved_sm = pathlib.Path(chart["sm_path"]).read_text(encoding="utf-8")
                self.assertEqual(chart["sm_text"], saved_sm)
                self.assertNotIn("Easy:", saved_sm)
                self.assertIn("Hard:", saved_sm)
                self.assertIn("Challenge:", saved_sm)
                # No-op filter when all returned blocks are requested retains full chart.
                stub.poll_calls = 0
                full_chart = online_jobs.execute_online_generation(
                    audio_path=str(audio),
                    output_dir=str(tmp_p / "out_full"),
                    settings={
                        "run_mode": "online",
                        "difficulties": ["Easy", "Hard", "Challenge"],
                        "export_song_folder": False,
                    },
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=str,
                    turnstile_token="tok",
                    cloud_api_url=base_url,
                    poll_interval_sec=0.0,
                )
                self.assertEqual(
                    [d["name"] for d in full_chart["difficulties"]],
                    ["Easy", "Hard", "Challenge"],
                )
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
