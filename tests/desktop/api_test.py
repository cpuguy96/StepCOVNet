import http.client
import json
import mimetypes
import os
import pathlib
import tempfile
import time
import types
import typing
import unittest
import wave
import zipfile
from unittest import mock

from stepcovnet.desktop import api as desktop_api
from stepcovnet.desktop import state as desktop_state


def _write_wav(path: pathlib.Path, *, frames: int = 2000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"\x01\x02" * frames)


class _FakeOutput:
    def __init__(self, title: str) -> None:
        self.title = title
        self.bpm = 120
        self.offset = 0.0
        self.beat_grid = types.SimpleNamespace(bpm=120.0)

    def generate_sm_output(self, *, music_filename: str = "") -> str:
        return (
            f"#TITLE:{self.title};\n#MUSIC:{music_filename};\n"
            "#OFFSET:0.000000;\n#BPMS:0.000=120.000;\n"
            "#NOTES:\n dance-single:\n StepCOVNet:\n Hard:\n 7:\n 0,0,0,0,0:\n"
            "1000\n0100\n0010\n0001\n;\n"
        )


def _fake_gen_module() -> mock.Mock:
    gen = mock.Mock(
        spec=[
            "load_arrow_model_auto",
            "generate_output_data",
            "export_stepmania_song_folder",
        ]
    )
    gen.load_arrow_model_auto.return_value = "arrow"
    gen.generate_output_data.side_effect = lambda **kw: _FakeOutput(kw["song_title"])

    def _export(output_data: _FakeOutput, *, audio_path: str, output_dir: pathlib.Path):
        song_dir = pathlib.Path(output_dir) / output_data.title
        song_dir.mkdir(parents=True, exist_ok=True)
        sm_p = song_dir / f"{output_data.title}.sm"
        sm_p.write_text(
            output_data.generate_sm_output(
                music_filename=pathlib.Path(audio_path).name
            ),
            encoding="utf-8",
        )
        dst_a = song_dir / pathlib.Path(audio_path).name
        dst_a.write_bytes(pathlib.Path(audio_path).read_bytes())
        return types.SimpleNamespace(
            song_dir=song_dir,
            sm_path=sm_p,
            audio_path=dst_a,
            jacket_path=None,
            banner_path=None,
            background_path=None,
        )

    gen.export_stepmania_song_folder.side_effect = _export
    return gen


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


def _read_sse_events(
    port: int,
    path: str,
    *,
    max_events: int = 20,
    stop_event_names: set[str] | None = None,
) -> list[tuple[str, dict]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    events: list[tuple[str, dict]] = []
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        assert resp.status == 200
        cur_event = "message"
        while len(events) < max_events:
            line = resp.readline()
            if not line:
                break
            text = line.decode("utf-8").strip()
            if not text or text.startswith(":"):
                continue
            if text.startswith("event:"):
                cur_event = text.split(":", 1)[1].strip()
            elif text.startswith("data:"):
                payload = json.loads(text.split(":", 1)[1].strip())
                events.append((cur_event, payload))
                if stop_event_names and cur_event in stop_event_names:
                    break
        return events
    finally:
        conn.close()


class DesktopApiIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self._tmp.name)
        self.dist = self.root / "dist"
        self.dist.mkdir()
        (self.dist / "index.html").write_text(
            "<html><head><title>Studio</title></head><body>ok</body></html>",
            encoding="utf-8",
        )
        (self.dist / "app.js").write_text("console.log('ok');", encoding="utf-8")

        pretrained_stub = mock.Mock(
            spec=["resolve_onset_model_path", "resolve_arrow_model_path"]
        )
        pretrained_stub.resolve_onset_model_path.return_value = "o.pt"
        pretrained_stub.resolve_arrow_model_path.return_value = "a.pt"
        bt_stub = mock.Mock(spec=["load_onset_model_auto"])
        bt_stub.load_onset_model_auto.return_value = "onset"

        self.state = desktop_state.DesktopState(
            app_root=self.root / "app",
            cache_dir=self.root / "cache",
            generator_mod=_fake_gen_module(),
            beat_tracking_mod=bt_stub,
            pretrained_mod=pretrained_stub,
        )
        self.server = desktop_api.DesktopApiServer(
            self.state, ui_dist_dir=self.dist
        ).start()
        self.port = self.server.port
        self.tok_hdr = {desktop_api.TOKEN_HEADER: self.server.token}

    def tearDown(self) -> None:
        self.server.stop()
        self._tmp.cleanup()

    def test_security_host_origin_token_and_static_injection(self) -> None:
        # Static index injects session token.
        status, _, html = _request(self.port, "GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(self.server.token, html.decode("utf-8"))

        # Static asset serves deterministic JS MIME even if OS mimetypes returns text/plain.
        with mock.patch.object(
            mimetypes,
            "guess_type",
            return_value=("text/plain", None),
            autospec=True,
        ):
            status_js, hdr_js, js = _request(self.port, "GET", "/app.js")
        self.assertEqual(status_js, 200)
        self.assertEqual(
            hdr_js.get("Content-Type"), "application/javascript; charset=utf-8"
        )
        self.assertIn(b"console.log", js)
        status_trav, _, _ = _request(self.port, "GET", "/../../etc/passwd")
        self.assertEqual(status_trav, 403)

        # Missing token rejected with 401.
        status_no_tok, _, _ = _request(self.port, "GET", "/api/bootstrap")
        self.assertEqual(status_no_tok, 401)

        # Bad Host rejected with 403 (DNS rebinding guard).
        status_host, _, _ = _request(
            self.port,
            "GET",
            "/api/bootstrap",
            headers={**self.tok_hdr, "Host": "evil.example:80"},
        )
        self.assertEqual(status_host, 403)

        # Bad Origin rejected with 403.
        status_orig, _, _ = _request(
            self.port,
            "GET",
            "/api/bootstrap",
            headers={**self.tok_hdr, "Origin": "https://evil.example"},
        )
        self.assertEqual(status_orig, 403)

        # Valid bootstrap returns expected keys and blank default output folder.
        status_ok, _, raw = _request(
            self.port, "GET", "/api/bootstrap", headers=self.tok_hdr
        )
        self.assertEqual(status_ok, 200)
        boot = json.loads(raw)
        self.assertFalse(boot["prefs"]["remember_output_folder"])
        self.assertEqual(boot["prefs"]["saved_output_dir"], "")
        self.assertFalse(boot["prefs"]["walkthrough_completed"])
        self.assertEqual(boot["server_token"], self.server.token)

    def test_prefs_inspect_media_range_jobs_polish_and_export_zip(self) -> None:
        audio = self.root / "track.wav"
        out_dir = self.root / "output"
        _write_wav(audio, frames=2000)

        # Update prefs.
        st, _, raw = _request(
            self.port,
            "POST",
            "/api/prefs",
            headers=self.tok_hdr,
            body={"walkthrough_completed": True},
        )
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(raw)["walkthrough_completed"])

        # Inspect track and test HTTP Range 206 + 416.
        st_i, _, raw_i = _request(
            self.port,
            "POST",
            "/api/track/inspect",
            headers=self.tok_hdr,
            body={"audio_path": str(audio)},
        )
        self.assertEqual(st_i, 200)
        info = json.loads(raw_i)
        media_url = info["audio_url"]
        st_full, hdr_full, body_full = _request(self.port, "GET", media_url)
        self.assertEqual(st_full, 200)
        self.assertEqual(hdr_full.get("Accept-Ranges"), "bytes")
        self.assertEqual(len(body_full), audio.stat().st_size)

        st_r, hdr_r, body_r = _request(
            self.port, "GET", media_url, headers={"Range": "bytes=0-99"}
        )
        self.assertEqual(st_r, 206)
        self.assertEqual(len(body_r), 100)
        self.assertTrue(hdr_r.get("Content-Range", "").startswith("bytes 0-99/"))

        st_416, _, _ = _request(
            self.port, "GET", media_url, headers={"Range": "bytes=9999999-"}
        )
        self.assertEqual(st_416, 416)

        st_404, _, _ = _request(
            self.port, "GET", f"/api/media/doesnotexist?token={self.server.token}"
        )
        self.assertEqual(st_404, 404)

        # POST /api/jobs with blank output_dir stages an unsaved Studio preview,
        # supports Quick Polish, and persists to disk via POST /api/charts/<id>/save.
        st_prev, _, raw_prev = _request(
            self.port,
            "POST",
            "/api/jobs",
            headers=self.tok_hdr,
            body={
                "audio_path": str(audio),
                "output_dir": "",
                "settings": {"preset": "default"},
            },
        )
        self.assertEqual(st_prev, 202)
        prev_job_id = json.loads(raw_prev)["job_id"]
        prev_events = _read_sse_events(
            self.port,
            f"/api/jobs/{prev_job_id}/events?token={self.server.token}",
            stop_event_names={"done", "error", "cancelled"},
        )
        self.assertEqual(prev_events[-1][0], "done")
        preview_chart = prev_events[-1][1]["chart"]
        self.assertFalse(preview_chart["saved"])
        self.assertEqual(preview_chart["output_dir"], "")
        self.assertEqual(
            [c["id"] for c in self.state.recent_charts.list()], [preview_chart["id"]]
        )
        self.assertFalse(self.state.recent_charts.list()[0]["saved"])

        # Polish works on unsaved preview, then /save exports it to user folder.
        st_prev_pol, _, raw_prev_pol = _request(
            self.port,
            "POST",
            f"/api/charts/{preview_chart['id']}/polish",
            headers=self.tok_hdr,
            body={"offset_delta_ms": -5.0, "title": "Preview Mix"},
        )
        self.assertEqual(st_prev_pol, 200)
        self.assertFalse(json.loads(raw_prev_pol)["saved"])

        saved_dir = self.root / "saved_from_preview"
        st_save_bad, _, _ = _request(
            self.port,
            "POST",
            f"/api/charts/{preview_chart['id']}/save",
            headers=self.tok_hdr,
            body={"output_dir": ""},
        )
        self.assertEqual(st_save_bad, 400)

        st_save, _, raw_save = _request(
            self.port,
            "POST",
            f"/api/charts/{preview_chart['id']}/save",
            headers=self.tok_hdr,
            body={"output_dir": str(saved_dir)},
        )
        self.assertEqual(st_save, 200)
        saved_chart = json.loads(raw_save)
        self.assertTrue(saved_chart["saved"])
        self.assertEqual(saved_chart["title"], "Preview Mix")
        self.assertTrue(pathlib.Path(saved_chart["sm_path"]).is_file())
        self.assertEqual(len(self.state.recent_charts.list()), 1)

        # Launch direct-save job & stream real SSE until done.
        st_job, _, raw_job = _request(
            self.port,
            "POST",
            "/api/jobs",
            headers=self.tok_hdr,
            body={
                "audio_path": str(audio),
                "output_dir": str(out_dir),
                "settings": {"preset": "default"},
            },
        )
        self.assertEqual(st_job, 202)
        job_id = json.loads(raw_job)["job_id"]
        sse_events = _read_sse_events(
            self.port,
            f"/api/jobs/{job_id}/events?token={self.server.token}",
            stop_event_names={"done", "error", "cancelled"},
        )
        self.assertEqual(sse_events[-1][0], "done")
        chart = sse_events[-1][1]["chart"]
        chart_id = chart["id"]

        # Cancel unknown job returns 404; known returns 200.
        self.assertEqual(
            _request(
                self.port, "POST", "/api/jobs/unknown/cancel", headers=self.tok_hdr
            )[0],
            404,
        )
        self.assertEqual(
            _request(
                self.port, "POST", f"/api/jobs/{job_id}/cancel", headers=self.tok_hdr
            )[0],
            200,
        )

        # Polish chart.
        st_pol, _, raw_pol = _request(
            self.port,
            "POST",
            f"/api/charts/{chart_id}/polish",
            headers=self.tok_hdr,
            body={"offset_delta_ms": 10.0, "title": "Remastered"},
        )
        self.assertEqual(st_pol, 200)
        polished = json.loads(raw_pol)
        self.assertEqual(polished["title"], "Remastered")
        self.assertAlmostEqual(polished["offset_sec"], 0.01, places=5)

        # Reopen chart.
        st_open, _, raw_open = _request(
            self.port, "POST", f"/api/charts/{chart_id}/open", headers=self.tok_hdr
        )
        self.assertEqual(st_open, 200)
        self.assertEqual(json.loads(raw_open)["chart"]["title"], "Remastered")

        # Export ZIP.
        zip_dest = self.root / "exported.zip"
        st_zip, _, raw_zip = _request(
            self.port,
            "POST",
            f"/api/charts/{chart_id}/export-zip",
            headers=self.tok_hdr,
            body={"dest_path": str(zip_dest)},
        )
        self.assertEqual(st_zip, 200)
        self.assertTrue(pathlib.Path(json.loads(raw_zip)["zip_path"]).is_file())
        with zipfile.ZipFile(zip_dest, "r") as zf:
            self.assertTrue(any(n.endswith(".sm") for n in zf.namelist()))

    def test_recent_remove_clear_and_stale_open_pruning(self) -> None:
        song_a = self.root / "rec_a"
        song_b = self.root / "rec_b"
        song_a.mkdir()
        song_b.mkdir()
        audio_a = song_a / "a.wav"
        audio_b = song_b / "b.wav"
        _write_wav(audio_a)
        _write_wav(audio_b)
        sm_a = song_a / "a.sm"
        sm_b = song_b / "b.sm"
        sm_a.write_text("#TITLE:Song A;\n#BPMS:0=120;\n", encoding="utf-8")
        sm_b.write_text("#TITLE:Song B;\n#BPMS:0=140;\n", encoding="utf-8")

        self.state.record_chart(
            {
                "id": "rec-a",
                "title": "Song A",
                "sm_path": str(sm_a),
                "song_dir": str(song_a),
                "audio_path": str(audio_a),
            }
        )
        self.state.record_chart(
            {
                "id": "rec-b",
                "title": "Song B",
                "sm_path": str(sm_b),
                "song_dir": str(song_b),
                "audio_path": str(audio_b),
            }
        )

        # Unauthenticated removal/clear must be rejected.
        self.assertEqual(
            _request(self.port, "POST", "/api/recent/rec-a/remove")[0], 401
        )
        self.assertEqual(_request(self.port, "POST", "/api/recent/clear")[0], 401)

        # Remove single entry keeps files on disk and preserves active session actions
        # (open, polish, export-zip) without silently resurrecting it into Recent.
        st_rm, _, raw_rm = _request(
            self.port, "POST", "/api/recent/rec-a/remove", headers=self.tok_hdr
        )
        self.assertEqual(st_rm, 200)
        self.assertTrue(json.loads(raw_rm)["removed"])
        self.assertEqual([c["id"] for c in self.state.recent_charts.list()], ["rec-b"])
        self.assertTrue(sm_a.is_file())
        self.assertEqual(
            _request(self.port, "POST", "/api/charts/rec-a/open", headers=self.tok_hdr)[
                0
            ],
            200,
        )
        st_pol, _, raw_pol = _request(
            self.port,
            "POST",
            "/api/charts/rec-a/polish",
            headers=self.tok_hdr,
            body={"title": "Song A Edited"},
        )
        self.assertEqual(st_pol, 200)
        self.assertEqual(json.loads(raw_pol)["title"], "Song A Edited")
        self.assertEqual([c["id"] for c in self.state.recent_charts.list()], ["rec-b"])
        reloaded_store = desktop_state.RecentChartsStore(cache_dir=self.state.cache_dir)
        self.assertEqual([c["id"] for c in reloaded_store.list()], ["rec-b"])
        rec_a_zip = self.root / "rec_a_export.zip"
        self.assertEqual(
            _request(
                self.port,
                "POST",
                "/api/charts/rec-a/export-zip",
                headers=self.tok_hdr,
                body={"dest_path": str(rec_a_zip)},
            )[0],
            200,
        )
        self.assertTrue(rec_a_zip.is_file())

        # Deleting rec-b's .sm on disk causes /open to return 404 + pruned=True and drop it.
        sm_b.unlink()
        st_gone, _, raw_gone = _request(
            self.port, "POST", "/api/charts/rec-b/open", headers=self.tok_hdr
        )
        self.assertEqual(st_gone, 404)
        self.assertTrue(json.loads(raw_gone)["pruned"])
        self.assertEqual(self.state.recent_charts.list(), [])
        self.assertIsNone(self.state.get_chart("rec-b"))

        # Real batch item evicted past BOTH Recent (12) AND _session_charts (16)
        # still opens via QueueManager fallback (HTTP 200), polishes cleanly without
        # resurrecting into Recent, and prunes cleanly when its files are deleted.
        batch_out = self.root / "batch_evict_out"
        batch_out.mkdir()
        st_qadd, _, _ = _request(
            self.port,
            "POST",
            "/api/queue/add",
            headers=self.tok_hdr,
            body={"paths": [str(audio_a)], "output_dir": str(batch_out)},
        )
        self.assertEqual(st_qadd, 200)
        st_qstart, _, _ = _request(
            self.port,
            "POST",
            "/api/queue/start",
            headers=self.tok_hdr,
            body={"output_dir": str(batch_out), "settings": {"preset": "default"}},
        )
        self.assertEqual(st_qstart, 200)
        deadline = time.monotonic() + 5.0
        q_chart: dict | None = None
        while time.monotonic() < deadline:
            snap = self.state.queue.snapshot()
            if snap["items"] and snap["items"][0]["status"] == "done":
                q_chart = snap["items"][0]["chart"]
                break
            time.sleep(0.02)
        assert q_chart is not None
        q_cid = str(q_chart["id"])
        # Record 30 subsequent charts to evict q_cid past Recent (12) + _session_charts (16).
        for idx in range(30):
            b_dir = self.root / f"batch_open_{idx}"
            b_dir.mkdir()
            b_sm = b_dir / f"b{idx}.sm"
            b_sm.write_text(f"#TITLE:Batch {idx};\n#BPMS:0=120;\n", encoding="utf-8")
            self.state.record_chart(
                {
                    "id": f"bo-{idx}",
                    "title": f"Batch {idx}",
                    "sm_path": str(b_sm),
                    "song_dir": str(b_dir),
                    "audio_path": str(audio_a),
                }
            )
        self.assertNotIn(q_cid, [c["id"] for c in self.state.recent_charts.list()])
        st_ev, _, raw_ev = _request(
            self.port, "POST", f"/api/charts/{q_cid}/open", headers=self.tok_hdr
        )
        self.assertEqual(st_ev, 200)
        self.assertEqual(json.loads(raw_ev)["chart"]["id"], q_cid)
        st_qpol, _, raw_qpol = _request(
            self.port,
            "POST",
            f"/api/charts/{q_cid}/polish",
            headers=self.tok_hdr,
            body={"title": "Evicted Batch Polished"},
        )
        self.assertEqual(st_qpol, 200)
        self.assertEqual(json.loads(raw_qpol)["title"], "Evicted Batch Polished")
        self.assertNotIn(q_cid, [c["id"] for c in self.state.recent_charts.list()])
        # Deleting the evicted batch chart's .sm makes prune_missing_charts report it
        # and clear it from QueueManager.
        pathlib.Path(q_chart["sm_path"]).unlink()
        _, pruned_ids = self.state.prune_missing_charts()
        self.assertIn(q_cid, pruned_ids)
        self.assertIsNone(self.state.queue.get_completed_chart(q_cid))
        self.state.clear_recent()

        # Clear removes all remaining persisted entries without touching files.
        self.state.record_chart(
            {
                "id": "rec-a",
                "title": "Song A",
                "sm_path": str(sm_a),
                "song_dir": str(song_a),
                "audio_path": str(audio_a),
            }
        )
        st_clr, _, raw_clr = _request(
            self.port, "POST", "/api/recent/clear", headers=self.tok_hdr
        )
        self.assertEqual(st_clr, 200)
        self.assertEqual(json.loads(raw_clr)["removed"], 1)
        self.assertEqual(self.state.recent_charts.list(), [])
        self.assertTrue(sm_a.is_file())

        # Clear Cache prunes temporary previews from Recent while preserving saved charts.
        prev_dir = self.state.cache_dir / "previews" / "prev_clear_test"
        prev_dir.mkdir(parents=True)
        prev_sm = prev_dir / "temp.sm"
        prev_sm.write_text("#TITLE:Temp Preview;\n#BPMS:0=120;\n", encoding="utf-8")
        self.state.record_chart(
            {
                "id": "rec-a",
                "title": "Song A",
                "sm_path": str(sm_a),
                "song_dir": str(song_a),
                "audio_path": str(audio_a),
                "saved": True,
            }
        )
        self.state.record_chart(
            {
                "id": "prev-temp",
                "title": "Temp Preview",
                "sm_path": str(prev_sm),
                "song_dir": str(prev_dir),
                "audio_path": str(audio_a),
                "saved": False,
            }
        )
        st_cc, _, raw_cc = _request(
            self.port, "POST", "/api/models/cache/clear", headers=self.tok_hdr
        )
        self.assertEqual(st_cc, 200)
        cc_payload = json.loads(raw_cc)
        self.assertEqual([c["id"] for c in cc_payload["recent_charts"]], ["rec-a"])
        self.assertEqual(cc_payload["pruned_chart_ids"], ["prev-temp"])
        self.assertEqual([c["id"] for c in self.state.recent_charts.list()], ["rec-a"])
        self.assertFalse(prev_sm.is_file())
        self.assertTrue(sm_a.is_file())

    def test_queue_models_and_reveal_endpoints(self) -> None:
        audio = self.root / "q.wav"
        out_dir = self.root / "qout"
        _write_wav(audio)

        # Queue endpoints.
        self.assertEqual(
            _request(self.port, "GET", "/api/queue", headers=self.tok_hdr)[0], 200
        )
        st_add, _, raw_add = _request(
            self.port,
            "POST",
            "/api/queue/add",
            headers=self.tok_hdr,
            body={
                "paths": [str(audio)],
                "pack_name": "Pack1",
                "output_dir": str(out_dir),
            },
        )
        self.assertEqual(st_add, 200)
        item_id = json.loads(raw_add)["items"][0]["id"]
        self.assertEqual(
            _request(
                self.port,
                "POST",
                f"/api/queue/retry/{item_id}",
                headers=self.tok_hdr,
            )[0],
            200,
        )
        self.assertEqual(
            _request(
                self.port,
                "POST",
                f"/api/queue/remove/{item_id}",
                headers=self.tok_hdr,
            )[0],
            200,
        )
        self.assertEqual(
            _request(self.port, "POST", "/api/queue/pause", headers=self.tok_hdr)[0],
            200,
        )
        self.assertEqual(
            _request(self.port, "POST", "/api/queue/cancel", headers=self.tok_hdr)[0],
            200,
        )
        self.assertEqual(
            _request(self.port, "POST", "/api/queue/clear", headers=self.tok_hdr)[0],
            200,
        )

        # Models endpoints.
        self.assertEqual(
            _request(self.port, "GET", "/api/models", headers=self.tok_hdr)[0], 200
        )
        self.assertEqual(
            _request(self.port, "POST", "/api/models/unload", headers=self.tok_hdr)[0],
            200,
        )
        self.assertEqual(
            _request(
                self.port, "POST", "/api/models/cache/clear", headers=self.tok_hdr
            )[0],
            200,
        )
        # /api/models/remove rejects bad target (400), conflicts when exec_lock is held (409),
        # and removes weights cleanly when idle (200).
        self.assertEqual(
            _request(
                self.port,
                "POST",
                "/api/models/remove",
                headers=self.tok_hdr,
                body={"preset": "bad"},
            )[0],
            400,
        )
        self.assertTrue(self.server.state.try_acquire_exec_lock())
        try:
            self.assertEqual(
                _request(
                    self.port,
                    "POST",
                    "/api/models/remove",
                    headers=self.tok_hdr,
                    body={"preset": "all"},
                )[0],
                409,
            )
            self.assertEqual(
                _request(
                    self.port,
                    "POST",
                    "/api/models/import",
                    headers=self.tok_hdr,
                    body={"folder_path": str(self.root)},
                )[0],
                409,
            )
            self.assertEqual(
                _request(
                    self.port,
                    "POST",
                    "/api/models/download",
                    headers=self.tok_hdr,
                    body={"preset": "fast"},
                )[0],
                409,
            )
        finally:
            self.server.state.release_exec_lock()

        # Mutual exclusion between model ops (remove/download/import) and jobs/queue.
        rem_tok = self.server.state.try_acquire_model_op("remove")
        self.assertIsNotNone(rem_tok)
        assert rem_tok is not None
        try:
            self.assertEqual(
                _request(
                    self.port,
                    "POST",
                    "/api/models/download",
                    headers=self.tok_hdr,
                    body={"preset": "fast"},
                )[0],
                409,
            )
            self.assertEqual(
                _request(
                    self.port,
                    "POST",
                    "/api/models/import",
                    headers=self.tok_hdr,
                    body={"folder_path": str(self.root)},
                )[0],
                409,
            )
            self.assertEqual(
                _request(
                    self.port,
                    "POST",
                    "/api/models/remove",
                    headers=self.tok_hdr,
                    body={"preset": "all"},
                )[0],
                409,
            )
            self.assertEqual(
                _request(
                    self.port,
                    "POST",
                    "/api/jobs",
                    headers=self.tok_hdr,
                    body={"audio_path": str(audio), "output_dir": str(out_dir)},
                )[0],
                409,
            )
            self.assertEqual(
                _request(
                    self.port,
                    "POST",
                    "/api/queue/start",
                    headers=self.tok_hdr,
                    body={"output_dir": str(out_dir)},
                )[0],
                409,
            )
        finally:
            self.server.state.release_model_op(rem_tok)
        import_dir = self.root / "import_models"
        import_dir.mkdir()
        (import_dir / "custom.pt").write_bytes(b"pt")
        st_imp, _, raw_imp = _request(
            self.port,
            "POST",
            "/api/models/import",
            headers=self.tok_hdr,
            body={"folder_path": str(import_dir)},
        )
        self.assertEqual(st_imp, 200)
        imp_payload = json.loads(raw_imp)
        self.assertEqual(imp_payload["imported_files"], 1)
        self.assertIn("models/imported/custom.pt", imp_payload["imported_paths"])

        # target="encoders" deletes only hf_cache/torch_cache while preserving imported models.
        enc_cache_dir = self.root / "cache"
        enc_dir = enc_cache_dir / "torch_cache"
        enc_dir.mkdir(parents=True, exist_ok=True)
        (enc_dir / "beat_this.ckpt").write_bytes(b"enc-weights")
        with mock.patch.dict(
            os.environ,
            {"STEPCOVNET_CACHE_DIR": str(enc_cache_dir)},
            clear=False,
        ):
            st_enc, _, raw_enc = _request(
                self.port,
                "POST",
                "/api/models/remove",
                headers=self.tok_hdr,
                body={"preset": "encoders"},
            )
            self.assertEqual(st_enc, 200)
            enc_payload = json.loads(raw_enc)
            self.assertTrue(enc_payload["ok"])
            self.assertEqual(enc_payload["removed_files"], 1)
            self.assertEqual(enc_payload["models"]["disk"]["encoders_bytes"], 0)
            self.assertTrue((self.root / "app/models/imported/custom.pt").is_file())

            st_rem, _, raw_rem = _request(
                self.port,
                "POST",
                "/api/models/remove",
                headers=self.tok_hdr,
                body={"preset": "all"},
            )
        self.assertEqual(st_rem, 200)
        rem_payload = json.loads(raw_rem)
        self.assertTrue(rem_payload["ok"])
        self.assertGreaterEqual(rem_payload["removed_files"], 1)
        self.assertEqual(rem_payload["models"]["disk"]["models_bytes"], 0)

        # Non-audio files rejected by /api/track/inspect.
        non_audio = self.root / "secret.txt"
        non_audio.write_text("nope", encoding="utf-8")
        st_bad_audio, _, _ = _request(
            self.port,
            "POST",
            "/api/track/inspect",
            headers=self.tok_hdr,
            body={"audio_path": str(non_audio)},
        )
        self.assertEqual(st_bad_audio, 400)

        # /api/media/preview serves selected cover images and rejects invalid paths/types.
        cover_img = self.root / "cover_art.png"
        cover_bytes = b"\x89PNG\r\n\x1a\nfake-png-payload"
        cover_img.write_bytes(cover_bytes)
        st_prev, _, raw_prev = _request(
            self.port,
            "POST",
            "/api/media/preview",
            headers=self.tok_hdr,
            body={"path": str(cover_img)},
        )
        self.assertEqual(st_prev, 200)
        prev_payload = json.loads(raw_prev)
        self.assertTrue(prev_payload["ok"])
        self.assertEqual(prev_payload["filename"], "cover_art.png")
        st_img, _, raw_img = _request(
            self.port, "GET", prev_payload["url"], headers=self.tok_hdr
        )
        self.assertEqual(st_img, 200)
        self.assertEqual(raw_img, cover_bytes)

        self.assertEqual(
            _request(
                self.port,
                "POST",
                "/api/media/preview",
                headers=self.tok_hdr,
                body={"path": ""},
            )[0],
            400,
        )
        self.assertEqual(
            _request(
                self.port,
                "POST",
                "/api/media/preview",
                headers=self.tok_hdr,
                body={"path": str(non_audio)},
            )[0],
            400,
        )
        self.assertEqual(
            _request(
                self.port,
                "POST",
                "/api/media/preview",
                headers=self.tok_hdr,
                body={"path": str(self.root / "missing.png")},
            )[0],
            404,
        )
        svg_img = self.root / "bad.svg"
        svg_img.write_text("<svg></svg>", encoding="utf-8")
        self.assertEqual(
            _request(
                self.port,
                "POST",
                "/api/media/preview",
                headers=self.tok_hdr,
                body={"path": str(svg_img)},
            )[0],
            400,
        )
        st_outside, _, raw_outside = _request(
            self.port,
            "POST",
            "/api/media/preview",
            headers=self.tok_hdr,
            body={"path": "/etc/passwd"},
        )
        self.assertEqual(st_outside, 400)
        self.assertIn("outside", raw_outside.decode("utf-8").lower())

        # UNC paths rejected by reveal_in_file_manager.
        self.assertFalse(desktop_api.reveal_in_file_manager(r"\\evil-host\share\x"))

        # Reveal endpoint (mocked OS launcher).
        with mock.patch.object(
            desktop_api, "reveal_in_file_manager", return_value=True, autospec=True
        ):
            st_rev, _, raw_rev = _request(
                self.port,
                "POST",
                "/api/system/reveal",
                headers=self.tok_hdr,
                body={"path": str(audio)},
            )
            self.assertEqual(st_rev, 200)
            self.assertTrue(json.loads(raw_rev)["ok"])

        # Updates check + allowlisted open-url endpoints.
        with mock.patch.object(
            desktop_api.desktop_updates,
            "check_for_app_update",
            return_value={
                "checked": True,
                "current_version": "2.1.1",
                "latest_version": "2.1.2",
                "update_available": True,
                "release_url": "https://stepcov.net/download",
                "download_url": "https://stepcov.net/download",
                "channel": "direct",
                "release_notes": "Bug fixes",
                "checked_at": 100.0,
                "cached": False,
            },
            autospec=True,
        ):
            st_upd, _, raw_upd = _request(
                self.port, "GET", "/api/updates?force=1", headers=self.tok_hdr
            )
            self.assertEqual(st_upd, 200)
            self.assertTrue(json.loads(raw_upd)["update_available"])

        with mock.patch.object(
            desktop_api.desktop_updates.webbrowser,
            "open",
            return_value=True,
            autospec=True,
        ):
            st_open_ok, _, raw_open_ok = _request(
                self.port,
                "POST",
                "/api/system/open-url",
                headers=self.tok_hdr,
                body={"url": "https://stepcov.net/download"},
            )
            self.assertEqual(st_open_ok, 200)
            self.assertTrue(json.loads(raw_open_ok)["ok"])
        self.assertEqual(
            _request(
                self.port,
                "POST",
                "/api/system/open-url",
                headers=self.tok_hdr,
                body={"url": "https://evil.example/phish"},
            )[0],
            400,
        )
        self.assertEqual(
            _request(
                self.port,
                "POST",
                "/api/system/open-url",
                headers=self.tok_hdr,
                body={"url": ""},
            )[0],
            400,
        )

        # Failed downloads.start releases both exec_lock and model_op reservation.
        with mock.patch.object(
            self.state.downloads,
            "start",
            side_effect=RuntimeError("thread start failed"),
            autospec=True,
        ):
            self.assertEqual(
                _request(
                    self.port,
                    "POST",
                    "/api/models/download",
                    headers=self.tok_hdr,
                    body={"preset": "fast"},
                )[0],
                503,
            )
        self.assertFalse(self.state.is_model_op_active())
        self.assertTrue(self.state.try_acquire_exec_lock())
        self.state.release_exec_lock()

        # Startup superseded-checkpoint pruning on portable roots (normal, busy, error).
        with tempfile.TemporaryDirectory() as ptmp:
            proot = pathlib.Path(ptmp) / "portable"
            (proot / "app").mkdir(parents=True)
            (proot / "app" / "bundle_manifest.json").write_text(
                '{"version":"2.1.2"}', encoding="utf-8"
            )
            pstate = desktop_state.DesktopState(
                app_root=proot, cache_dir=pathlib.Path(ptmp) / "cache"
            )
            prune_calls: list[pathlib.Path] = []
            with mock.patch.object(
                desktop_api.desktop_updates,
                "prune_superseded_release_checkpoints",
                side_effect=lambda r, **_kw: (
                    prune_calls.append(pathlib.Path(r)) or (0, 0)
                ),
                autospec=True,
            ):
                psrv = desktop_api.DesktopApiServer(pstate, ui_dist_dir=proot / "ui")
                psrv.start()
                psrv.stop()
            self.assertEqual(prune_calls, [proot.resolve()])

            # Busy model_op causes startup prune to skip cleanly.
            tok = pstate.try_acquire_model_op("busy")
            assert tok is not None
            try:
                with mock.patch.object(
                    desktop_api.desktop_updates,
                    "prune_superseded_release_checkpoints",
                    side_effect=lambda *_a, **_kw: prune_calls.append(proot) or (0, 0),
                    autospec=True,
                ):
                    psrv2 = desktop_api.DesktopApiServer(
                        pstate, ui_dist_dir=proot / "ui"
                    )
                    psrv2.start()
                    psrv2.stop()
            finally:
                pstate.release_model_op(tok)
            self.assertEqual(len(prune_calls), 1)

            # Busy exec_lock causes startup prune to release model_op and skip.
            self.assertTrue(pstate.try_acquire_exec_lock())
            try:
                with mock.patch.object(
                    desktop_api.desktop_updates,
                    "prune_superseded_release_checkpoints",
                    side_effect=lambda *_a, **_kw: prune_calls.append(proot) or (0, 0),
                    autospec=True,
                ):
                    psrv3 = desktop_api.DesktopApiServer(
                        pstate, ui_dist_dir=proot / "ui"
                    )
                    psrv3.start()
                    psrv3.stop()
            finally:
                pstate.release_exec_lock()
            self.assertEqual(len(prune_calls), 1)
            self.assertFalse(pstate.is_model_op_active())

            # Prune exceptions are swallowed and locks are released cleanly.
            with mock.patch.object(
                desktop_api.desktop_updates,
                "prune_superseded_release_checkpoints",
                side_effect=OSError("disk error"),
                autospec=True,
            ):
                psrv4 = desktop_api.DesktopApiServer(pstate, ui_dist_dir=proot / "ui")
                psrv4.start()
                psrv4.stop()
            self.assertFalse(pstate.is_model_op_active())
            self.assertTrue(pstate.try_acquire_exec_lock())
            pstate.release_exec_lock()

        # Dev reload stamp endpoint returns non-empty stamp.
        st_stamp, _, raw_stamp = _request(
            self.port, "GET", "/api/dev/stamp", headers=self.tok_hdr
        )
        self.assertEqual(st_stamp, 200)
        self.assertTrue(json.loads(raw_stamp)["stamp"])

        # Dialog endpoints (mocked native picker).
        with (
            mock.patch.object(
                desktop_api.desktop_dialogs,
                "pick_folder",
                return_value="/chosen/out",
                autospec=True,
            ),
            mock.patch.object(
                desktop_api.desktop_dialogs,
                "pick_file",
                return_value="/chosen/song.mp3",
                autospec=True,
            ),
            mock.patch.object(
                desktop_api.desktop_dialogs,
                "pick_files",
                return_value=["/chosen/a.mp3", "/chosen/b.mp3"],
                autospec=True,
            ),
            mock.patch.object(
                desktop_api.desktop_dialogs,
                "save_zip",
                return_value="/chosen/out.zip",
                autospec=True,
            ),
        ):
            st_pf, _, raw_pf = _request(
                self.port,
                "POST",
                "/api/dialogs/pick-folder",
                headers=self.tok_hdr,
                body={},
            )
            self.assertEqual(st_pf, 200)
            self.assertEqual(json.loads(raw_pf)["path"], "/chosen/out")

            st_f1, _, raw_f1 = _request(
                self.port,
                "POST",
                "/api/dialogs/pick-file",
                headers=self.tok_hdr,
                body={"kind": "audio"},
            )
            self.assertEqual(st_f1, 200)
            self.assertEqual(json.loads(raw_f1)["path"], "/chosen/song.mp3")

            st_fm, _, raw_fm = _request(
                self.port,
                "POST",
                "/api/dialogs/pick-files",
                headers=self.tok_hdr,
                body={"kind": "audio"},
            )
            self.assertEqual(st_fm, 200)
            self.assertEqual(len(json.loads(raw_fm)["paths"]), 2)

            st_sz, _, raw_sz = _request(
                self.port,
                "POST",
                "/api/dialogs/save-zip",
                headers=self.tok_hdr,
                body={"default_name": "pack.zip"},
            )
            self.assertEqual(st_sz, 200)
            self.assertEqual(json.loads(raw_sz)["path"], "/chosen/out.zip")

        with mock.patch.object(
            desktop_api.desktop_dialogs,
            "pick_folder",
            side_effect=RuntimeError("No display"),
            autospec=True,
        ):
            st_503, _, _ = _request(
                self.port,
                "POST",
                "/api/dialogs/pick-folder",
                headers=self.tok_hdr,
                body={},
            )
            self.assertEqual(st_503, 503)

        with mock.patch.object(
            desktop_api.desktop_dialogs,
            "pick_folder",
            side_effect=desktop_api.desktop_dialogs.DialogBusyError(
                "A file dialog is already open."
            ),
            autospec=True,
        ):
            st_409, _, raw_409 = _request(
                self.port,
                "POST",
                "/api/dialogs/pick-folder",
                headers=self.tok_hdr,
                body={"title": "Select Auto-Save Folder"},
            )
            self.assertEqual(st_409, 409)
            self.assertIn("already open", json.loads(raw_409)["error"])

    def test_console_logs_endpoints_sse_and_full_polish_artwork(self) -> None:
        # Unauthenticated log requests rejected.
        st_no_tok, _, _ = _request(self.port, "GET", "/api/logs")
        self.assertEqual(st_no_tok, 401)

        # Authenticated GET /api/logs returns startup banner + after filtering.
        st_logs, _, raw_logs = _request(
            self.port, "GET", "/api/logs?after=bad", headers=self.tok_hdr
        )
        self.assertEqual(st_logs, 200)
        snap = json.loads(raw_logs)
        self.assertGreaterEqual(snap["total"], 1)
        self.assertTrue(
            any("StepCOVNet Studio ready" in e["text"] for e in snap["entries"])
        )

        # SSE stream emits initial snapshot, keepalive heartbeat, then live appended entry.
        import threading as _threading

        def _append_later() -> None:
            import time as _time

            _time.sleep(0.08)
            self.state.logs.append("Live stream test line", stream="stdout")

        def _wait_zero_log_subs() -> None:
            import time as _time

            deadline = _time.monotonic() + 2.0
            while self.state.logs._subscribers and _time.monotonic() < deadline:
                _time.sleep(0.01)
            self.assertEqual(len(self.state.logs._subscribers), 0)

        with mock.patch.object(desktop_api, "SSE_HEARTBEAT_SEC", 0.02):
            t = _threading.Thread(target=_append_later, daemon=True)
            t.start()
            events = _read_sse_events(
                self.port,
                f"/api/logs/events?token={self.server.token}",
                max_events=2,
                stop_event_names={"log"},
            )
            t.join(timeout=2.0)
            _wait_zero_log_subs()
        self.assertEqual(events[0][0], "snapshot")
        self.assertEqual(events[1][0], "log")
        self.assertEqual(events[1][1]["text"], "Live stream test line")

        # Early socket write failure during _begin_sse / initial snapshot unsubscribes cleanly.
        handler_cls = self.server._httpd.RequestHandlerClass
        orig_end_headers = handler_cls.end_headers

        def _broken_headers(self_h: object) -> None:
            raise BrokenPipeError("early disconnect")

        with mock.patch.object(
            handler_cls, "end_headers", side_effect=_broken_headers, autospec=True
        ):
            raw_conn_early = http.client.HTTPConnection(
                "127.0.0.1", self.port, timeout=3.0
            )
            raw_conn_early.request("GET", f"/api/logs/events?token={self.server.token}")
            with self.assertRaises((http.client.HTTPException, OSError)):
                raw_conn_early.getresponse()
            raw_conn_early.close()
        _wait_zero_log_subs()

        # Write failure on initial snapshot event also unsubscribes cleanly.
        class _BrokenWfile:
            def write(self, _data: bytes) -> int:
                raise BrokenPipeError("snapshot disconnect")

            def flush(self) -> None:
                return None

        def _break_wfile_after_headers(self_h: typing.Any) -> None:
            orig_end_headers(self_h)
            self_h.wfile = _BrokenWfile()

        with mock.patch.object(
            handler_cls,
            "end_headers",
            side_effect=_break_wfile_after_headers,
            autospec=True,
        ):
            raw_conn_snap = http.client.HTTPConnection(
                "127.0.0.1", self.port, timeout=3.0
            )
            raw_conn_snap.request("GET", f"/api/logs/events?token={self.server.token}")
            snap_resp = raw_conn_snap.getresponse()
            self.assertEqual(snap_resp.status, 200)
            snap_resp.read()
            raw_conn_snap.close()
        _wait_zero_log_subs()

        # Client disconnecting immediately on /api/logs/events exits cleanly without error.
        with mock.patch.object(desktop_api, "SSE_HEARTBEAT_SEC", 0.02):
            raw_conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3.0)
            raw_conn.request("GET", f"/api/logs/events?token={self.server.token}")
            raw_resp = raw_conn.getresponse()
            self.assertEqual(raw_resp.status, 200)
            raw_resp.readline()
            raw_conn.close()
            # Trigger a write against the closed SSE connection and wait for keepalive exit.
            self.state.logs.append("post-disconnect line", stream="stdout")
            import time as _time

            _time.sleep(0.06)

        # Hydrating a legacy .txt chart skips .sm header parsing cleanly.
        txt_chart = self.root / "legacy_chart.txt"
        txt_chart.write_text("TITLE Legacy\n", encoding="utf-8")
        hydrated_txt = self.state.hydrate_chart({"sm_path": str(txt_chart)})
        self.assertEqual(hydrated_txt["sm_text"], "TITLE Legacy\n")

        # POST /api/logs/clear clears buffered lines.
        st_clr, _, raw_clr = _request(
            self.port, "POST", "/api/logs/clear", headers=self.tok_hdr, body={}
        )
        self.assertEqual(st_clr, 200)
        self.assertTrue(json.loads(raw_clr)["ok"])
        st_after, _, raw_after = _request(
            self.port, "GET", "/api/logs", headers=self.tok_hdr
        )
        self.assertEqual(st_after, 200)
        self.assertEqual(json.loads(raw_after)["entries"], [])

        # Full polish endpoint updates genre, credit, sample preview, banner, and background.
        audio = self.root / "track2.wav"
        _write_wav(audio, frames=2000)
        st_j, _, raw_j = _request(
            self.port,
            "POST",
            "/api/jobs",
            headers=self.tok_hdr,
            body={
                "audio_path": str(audio),
                "title": "FullEdit",
                "settings": {"preset": "default"},
            },
        )
        self.assertEqual(st_j, 202)
        job_id = json.loads(raw_j)["job_id"]
        job_events = _read_sse_events(
            self.port,
            f"/api/jobs/{job_id}/events?token={self.server.token}",
            max_events=30,
            stop_event_names={"done", "error", "cancelled"},
        )
        chart_id = job_events[-1][1]["chart"]["id"]
        banner_img = self.root / "banner_custom.png"
        banner_img.write_bytes(b"\x89PNGbanner")
        bg_img = self.root / "bg_custom.webp"
        bg_img.write_bytes(b"RIFFbg")

        st_pol, _, raw_pol = _request(
            self.port,
            "POST",
            f"/api/charts/{chart_id}/polish",
            headers=self.tok_hdr,
            body={
                "genre": "Trance",
                "offset_sec": -0.045,
                "sample_start_sec": 22.0,
                "sample_length_sec": 18.0,
                "banner_image_path": str(banner_img),
                "bg_image_path": str(bg_img),
            },
        )
        self.assertEqual(st_pol, 200)
        polished = json.loads(raw_pol)
        self.assertEqual(polished["genre"], "Trance")
        self.assertEqual(polished["credit"], "StepCOVNet")
        self.assertAlmostEqual(polished["offset_sec"], -0.045, places=6)
        self.assertAlmostEqual(polished["sample_start_sec"], 22.0, places=3)
        self.assertAlmostEqual(polished["sample_length_sec"], 18.0, places=3)
        self.assertTrue(polished["banner_url"].startswith("/api/media/"))
        self.assertTrue(polished["bg_url"].startswith("/api/media/"))
        self.assertIn("&v=", polished["banner_url"])

        # Replacing same-extension banner produces a fresh cache-busted URL.
        banner_img_v2 = self.root / "banner_custom_v2.png"
        banner_img_v2.write_bytes(b"\x89PNGbanner-updated-longer-payload")
        st_pol2, _, raw_pol2 = _request(
            self.port,
            "POST",
            f"/api/charts/{chart_id}/polish",
            headers=self.tok_hdr,
            body={"banner_image_path": str(banner_img_v2)},
        )
        self.assertEqual(st_pol2, 200)
        polished2 = json.loads(raw_pol2)
        self.assertNotEqual(polished2["banner_url"], polished["banner_url"])

        # Clearing banner and bg removes them cleanly through hydrate_chart.
        st_clr_art, _, raw_clr_art = _request(
            self.port,
            "POST",
            f"/api/charts/{chart_id}/polish",
            headers=self.tok_hdr,
            body={"clear_banner": True, "clear_bg": True},
        )
        self.assertEqual(st_clr_art, 200)
        cleared_chart = json.loads(raw_clr_art)
        self.assertEqual(cleared_chart["banner_url"], "")
        self.assertEqual(cleared_chart["bg_url"], "")

    def test_index_inlines_escaped_bootstrap_and_caches_immutable_assets(self) -> None:
        self.state.update_prefs(
            {"remember_output_folder": True, "saved_output_dir": str(self.root)}
        )
        sm_path = self.root / "xss.sm"
        sm_path.write_text("#TITLE:Safe;\n#BPMS:0=120;\n", encoding="utf-8")
        self.state.recent_charts.upsert(
            {
                "id": "xss1",
                "title": "</script><img src=x>&\u2028\u2029",
                "sm_path": str(sm_path),
            }
        )
        st, _, html_bytes = _request(self.port, "GET", "/")
        self.assertEqual(st, 200)
        html = html_bytes.decode("utf-8")
        self.assertIn("window.__STEPCOVNET_TOKEN__=", html)
        self.assertIn("window.__STEPCOVNET_BOOTSTRAP__=", html)
        self.assertNotIn("</script><img", html)
        self.assertIn("\\u003c/script\\u003e", html)

        assets_dir = self.dist / "assets"
        assets_dir.mkdir(exist_ok=True)
        asset_file = assets_dir / "app-abc123.js"
        asset_file.write_text("console.log('v1');", encoding="utf-8")
        st1, hdr1, body1 = _request(self.port, "GET", "/assets/app-abc123.js")
        self.assertEqual(st1, 200)
        self.assertEqual(
            hdr1.get("Cache-Control"), "public, max-age=31536000, immutable"
        )
        self.assertEqual(body1, b"console.log('v1');")

        # Second request serves from in-memory cache; updating content invalidates it.
        st2, _, body2 = _request(self.port, "GET", "/assets/app-abc123.js")
        self.assertEqual(st2, 200)
        self.assertEqual(body2, b"console.log('v1');")

        asset_file.write_text("console.log('v2-updated');", encoding="utf-8")
        st3, _, body3 = _request(self.port, "GET", "/assets/app-abc123.js")
        self.assertEqual(st3, 200)
        self.assertEqual(body3, b"console.log('v2-updated');")

        # Normalized path check: /assets/../favicon.svg must NOT receive immutable Cache-Control.
        (self.dist / "favicon.svg").write_text("<svg/>", encoding="utf-8")
        st4, hdr4, _ = _request(self.port, "GET", "/assets/../favicon.svg")
        self.assertEqual(st4, 200)
        self.assertIsNone(hdr4.get("Cache-Control"))

        # POST /api/models/acceleration guards busy state, commits prefs only on
        # success/relaunch, and leaves prefs untouched on failure.
        self.state.update_prefs(
            {"pending_offline_preset": "", "settings": {"run_mode": "online"}}
        )
        with mock.patch.object(
            self.state.jobs, "is_running", return_value=True, autospec=True
        ):
            st_busy, _, _ = _request(
                self.port,
                "POST",
                "/api/models/acceleration",
                headers=self.tok_hdr,
                body={"backend": "offline_cpu"},
            )
            self.assertEqual(st_busy, 409)

        held_tok = self.state.try_acquire_model_op("import")
        assert held_tok is not None
        try:
            st_mod_busy, _, _ = _request(
                self.port,
                "POST",
                "/api/models/acceleration",
                headers=self.tok_hdr,
                body={"backend": "offline_cpu"},
            )
            self.assertEqual(st_mod_busy, 409)
        finally:
            self.state.release_model_op(held_tok)

        # Windows relaunch writes pending_offline_preset + offline mode after start() succeeds.
        with mock.patch.object(
            self.state.accel,
            "start",
            return_value={
                "op_id": "op_win",
                "backend": "offline_cpu",
                "status": "relaunching",
                "relaunching": True,
            },
            autospec=True,
        ):
            st_win, _, raw_win = _request(
                self.port,
                "POST",
                "/api/models/acceleration",
                headers=self.tok_hdr,
                body={"backend": "offline_cpu", "download_preset": "champion"},
            )
            self.assertEqual(st_win, 202)
            self.assertEqual(json.loads(raw_win)["op_id"], "op_win")
            self.assertEqual(self.state.prefs.pending_offline_preset, "champion")
            self.assertEqual(self.state.prefs.settings.run_mode, "offline")

            st_win2, _, _ = _request(
                self.port,
                "POST",
                "/api/models/acceleration",
                headers=self.tok_hdr,
                body={"backend": "cuda"},
            )
            self.assertEqual(st_win2, 202)

            st_win3, _, _ = _request(
                self.port,
                "POST",
                "/api/models/acceleration",
                headers=self.tok_hdr,
                body={"backend": "offline_cuda"},
            )
            self.assertEqual(st_win3, 202)

            # Even if update_prefs raises during relaunch, op_token is still released.
            with mock.patch.object(
                self.state,
                "update_prefs",
                side_effect=RuntimeError("prefs write failed"),
                autospec=True,
            ):
                st_win_err, _, _ = _request(
                    self.port,
                    "POST",
                    "/api/models/acceleration",
                    headers=self.tok_hdr,
                    body={"backend": "offline_cpu", "download_preset": "fast"},
                )
                self.assertEqual(st_win_err, 503)
            self.assertFalse(self.state.is_model_op_active())

        # POSIX async finish commits run_mode/preset only on status="done" and sets
        # pending_offline_preset only when restart_required=True; error leaves prefs intact.
        self.state.update_prefs(
            {"pending_offline_preset": "", "settings": {"run_mode": "online"}}
        )
        captured_cb: list[object] = []

        def _fake_posix_start(
            backend: str, *, on_finish: object = None
        ) -> dict[str, object]:
            captured_cb.append(on_finish)
            return {
                "op_id": "op_posix",
                "backend": backend,
                "status": "running",
                "relaunching": False,
            }

        with mock.patch.object(
            self.state.accel, "start", side_effect=_fake_posix_start, autospec=True
        ):
            st_err_cb, _, _ = _request(
                self.port,
                "POST",
                "/api/models/acceleration",
                headers=self.tok_hdr,
                body={"backend": "offline_cpu", "download_preset": "fast"},
            )
            self.assertEqual(st_err_cb, 202)
            cb_err = captured_cb.pop()
            assert callable(cb_err)
            cb_err({"status": "error", "restart_required": False})
            self.assertEqual(self.state.prefs.settings.run_mode, "online")
            self.assertEqual(self.state.prefs.pending_offline_preset, "")

            st_done_cb, _, _ = _request(
                self.port,
                "POST",
                "/api/models/acceleration",
                headers=self.tok_hdr,
                body={"backend": "offline_cpu", "download_preset": "fast"},
            )
            self.assertEqual(st_done_cb, 202)
            cb_done = captured_cb.pop()
            assert callable(cb_done)
            cb_done({"status": "done", "restart_required": False})
            self.assertEqual(self.state.prefs.settings.run_mode, "offline")
            self.assertEqual(self.state.prefs.pending_offline_preset, "")

            st_restart_cb, _, _ = _request(
                self.port,
                "POST",
                "/api/models/acceleration",
                headers=self.tok_hdr,
                body={"backend": "offline_cuda", "download_preset": "champion"},
            )
            self.assertEqual(st_restart_cb, 202)
            cb_restart = captured_cb.pop()
            assert callable(cb_restart)
            cb_restart({"status": "done", "restart_required": True})
            self.assertEqual(self.state.prefs.pending_offline_preset, "champion")

            st_no_preset_cb, _, _ = _request(
                self.port,
                "POST",
                "/api/models/acceleration",
                headers=self.tok_hdr,
                body={"backend": "offline_cpu"},
            )
            self.assertEqual(st_no_preset_cb, 202)
            cb_np = captured_cb.pop()
            assert callable(cb_np)
            cb_np({"status": "done", "restart_required": False})

            # Duplicate release call is idempotent.
            cb_np({"status": "done", "restart_required": False})

        # Immediate non-running, non-relaunching snapshot releases op_token cleanly.
        with mock.patch.object(
            self.state.accel,
            "start",
            return_value={
                "op_id": "op_imm",
                "backend": "cuda",
                "status": "done",
                "relaunching": False,
            },
            autospec=True,
        ):
            st_imm, _, _ = _request(
                self.port,
                "POST",
                "/api/models/acceleration",
                headers=self.tok_hdr,
                body={"backend": "cuda"},
            )
            self.assertEqual(st_imm, 202)

        # Synchronous start() error releases op_token and leaves prefs untouched.
        with mock.patch.object(
            self.state.accel,
            "start",
            side_effect=ValueError("accel busy"),
            autospec=True,
        ):
            st_err, _, _ = _request(
                self.port,
                "POST",
                "/api/models/acceleration",
                headers=self.tok_hdr,
                body={"backend": "offline_cpu", "download_preset": "fast"},
            )
            self.assertEqual(st_err, 400)
            self.assertEqual(self.state.prefs.pending_offline_preset, "champion")


if __name__ == "__main__":
    unittest.main()
