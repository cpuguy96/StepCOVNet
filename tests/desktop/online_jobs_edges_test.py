from __future__ import annotations

import email.message
import http.server
import io
import json
import pathlib
import tempfile
import threading
import typing
import unittest
import urllib.error
import urllib.request
import wave
from unittest import mock

from stepcovnet.desktop import online_jobs


def _write_wav(path: pathlib.Path) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"\x00\x00" * 800)


class _FakeHttpResponse(io.BytesIO):
    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class OnlineJobsEdgeHardeningTest(unittest.TestCase):
    """Verify non-finite/overflowing cloud BPM rejection and HTTPError closure."""

    def test_non_finite_and_overflow_bpm_ignored_during_poll_and_completion(
        self,
    ) -> None:
        huge_int = "1" + ("0" * 400)
        sm_inf = (
            "#TITLE:InfSm;\n"
            "#BPMS:0.000=Infinity;\n"
            "#NOTES:\n"
            "     dance-single:\n"
            "     StepCOVNet:\n"
            "     Easy:\n"
            "     3:\n"
            "     0,0,0,0,0:\n"
            "1000\n0000\n0010\n0000\n;\n"
        )
        poll_bodies = [
            b'{"status": "running", "stage": 1, "bpm": Infinity}',
            b'{"status": "running", "stage": 2, "bpm": NaN}',
            f'{{"status": "running", "stage": 3, "bpm": {huge_int}}}'.encode(),
            (
                b'{"status": "completed", "title": "InfSm", "bpm": Infinity, '
                + b'"sm_text": '
                + json.dumps(sm_inf).encode("utf-8")
                + b"}"
            ),
        ]
        state = {"poll_idx": 0}

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: typing.Any) -> None:
                del format, args

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                body = b'{"job_id": "job_inf_1234"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                idx = min(state["poll_idx"], len(poll_bodies) - 1)
                state["poll_idx"] += 1
                body = poll_bodies[idx]
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        seen_stages: list[tuple[str, float, str, float | None]] = []
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = pathlib.Path(tmp)
                audio = tmp_p / "song.wav"
                _write_wav(audio)
                chart = online_jobs.execute_online_generation(
                    audio_path=str(audio),
                    output_dir=str(tmp_p / "out"),
                    settings={"run_mode": "online", "export_song_folder": False},
                    cancel_event=threading.Event(),
                    on_stage=lambda s, p, m, b: seen_stages.append((s, p, m, b)),
                    register_media=str,
                    turnstile_token="tok",
                    cloud_api_url=f"http://127.0.0.1:{srv.server_address[1]}",
                    poll_interval_sec=0.0,
                )
        finally:
            srv.shutdown()
            srv.server_close()

        poll_bpms = [
            b for s, _, _, b in seen_stages if s in {"beats", "stage1", "stage2"}
        ]
        self.assertEqual(poll_bpms, [None, None, None])
        self.assertEqual(chart["bpm"], 120.0)

    def test_http_errors_close_underlying_response_streams_on_retry_and_failure(
        self,
    ) -> None:
        sm_ok = (
            "#TITLE:RetryClose;\n"
            "#BPMS:0.000=128.000;\n"
            "#NOTES:\n"
            "     dance-single:\n"
            "     StepCOVNet:\n"
            "     Easy:\n"
            "     3:\n"
            "     0,0,0,0,0:\n"
            "1000\n0000\n0010\n0000\n;\n"
        )
        retry_stream = io.BytesIO(b"temporary unavailable")
        fatal_stream = io.BytesIO(b'{"error": "Quota exceeded."}')
        done_body = json.dumps(
            {
                "status": "completed",
                "title": "RetryClose",
                "bpm": 128.0,
                "sm_text": sm_ok,
            }
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "song.wav"
            _write_wav(audio)

            # 1. Retryable 503 poll HTTPError closes its response stream before retrying.
            call_count = {"n": 0}

            def _open_with_retry(
                _self: urllib.request.OpenerDirector,
                _req: urllib.request.Request,
                timeout: float = 0.0,
            ) -> _FakeHttpResponse:
                del timeout
                call_count["n"] += 1
                if call_count["n"] == 1:
                    return _FakeHttpResponse(b'{"job_id": "job_retry_1234"}')
                if call_count["n"] == 2:
                    raise urllib.error.HTTPError(
                        "https://stepcov.net/api/desktop/jobs/job_retry_1234",
                        503,
                        "Service Unavailable",
                        email.message.Message(),
                        retry_stream,
                    )
                return _FakeHttpResponse(done_body)

            with mock.patch.object(
                urllib.request.OpenerDirector,
                "open",
                side_effect=_open_with_retry,
                autospec=True,
            ):
                chart = online_jobs.execute_online_generation(
                    audio_path=str(audio),
                    output_dir=str(tmp_p / "out_retry"),
                    settings={"run_mode": "online", "export_song_folder": False},
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=str,
                    turnstile_token="tok",
                    cloud_api_url="https://stepcov.net",
                    poll_interval_sec=0.0,
                )
            self.assertEqual(chart["bpm"], 128.0)
            self.assertTrue(retry_stream.closed)

            # 2. Fatal 429 HTTPError on POST closes its stream inside error extraction.
            def _open_with_429(
                _self: urllib.request.OpenerDirector,
                _req: urllib.request.Request,
                timeout: float = 0.0,
            ) -> _FakeHttpResponse:
                del timeout
                raise urllib.error.HTTPError(
                    "https://stepcov.net/api/desktop/jobs",
                    429,
                    "Too Many Requests",
                    email.message.Message(),
                    fatal_stream,
                )

            with (
                mock.patch.object(
                    urllib.request.OpenerDirector,
                    "open",
                    side_effect=_open_with_429,
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "Quota exceeded."),
            ):
                online_jobs.execute_online_generation(
                    audio_path=str(audio),
                    output_dir=str(tmp_p / "out_429"),
                    settings={"run_mode": "online", "export_song_folder": False},
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=str,
                    turnstile_token="tok",
                    cloud_api_url="https://stepcov.net",
                    poll_interval_sec=0.0,
                )
            self.assertTrue(fatal_stream.closed)


if __name__ == "__main__":
    unittest.main()
