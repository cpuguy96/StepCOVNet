from __future__ import annotations

import hashlib
import http.server
import json
import os
import pathlib
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import torch

from stepcovnet.desktop import jobs as desktop_jobs
from stepcovnet.desktop import jobs_exec, jobs_models, jobs_queue
from stepcovnet.desktop import models as desktop_models
from stepcovnet.generator import presets
from tests.desktop import _jobs_test_helpers as jobs_helpers


class JobManagerTest(unittest.TestCase):
    def test_cancel_aborts_immediately_and_triggers_torch_forward_hook(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "cancel.wav"
            jobs_helpers.write_wav(audio)
            cache = desktop_models.ModelSessionCache()
            onset_mod = torch.nn.Linear(4, 4)
            arrow_mod = types.SimpleNamespace(model=torch.nn.Linear(4, 4))

            started = threading.Event()
            release_gate = threading.Event()
            pretrained_stub = mock.Mock(
                spec=["resolve_onset_model_path", "resolve_arrow_model_path"]
            )
            pretrained_stub.resolve_onset_model_path.return_value = "o.pt"
            pretrained_stub.resolve_arrow_model_path.return_value = "a.pt"
            bt_stub = mock.Mock(spec=["load_onset_model_auto"])
            bt_stub.load_onset_model_auto.return_value = onset_mod
            gen_stub = jobs_helpers.make_fake_generator()
            gen_stub.load_arrow_model_auto.return_value = arrow_mod

            def _slow_generate(**kw):
                started.set()
                release_gate.wait(timeout=5.0)
                # Next forward pass must raise JobCancelledError via pre-hook.
                kw["onset_model"](torch.zeros(1, 4))
                return jobs_helpers.FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _slow_generate
            created: list[dict] = []
            jm = desktop_jobs.JobManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                preview_dir=tmp_p / "previews",
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            snap = jm.start_job(
                audio_path=str(audio),
                output_dir="",
                settings={"preset": "default"},
            )
            q = jm.subscribe(snap["job_id"])
            assert q is not None
            self.assertTrue(started.wait(timeout=5.0))

            # Cancel returns immediately with status=cancelled while worker is mid-flight.
            cancelled = jm.cancel_job(snap["job_id"])
            self.assertIsNotNone(cancelled)
            assert cancelled is not None
            self.assertEqual(cancelled["status"], "cancelled")
            self.assertFalse(jm.is_running())

            events: list[tuple[str, dict]] = []
            while True:
                item = q.get(timeout=5.0)
                if item is None:
                    break
                events.append(item)
            self.assertEqual(events[-1][0], "cancelled")

            release_gate.set()
            # Hooks are cleaned up in finally and cancelled job never records a chart.
            deadline = threading.Event()
            for _ in range(40):
                if len(onset_mod._forward_pre_hooks) == 0:
                    break
                deadline.wait(0.05)
            self.assertEqual(len(onset_mod._forward_pre_hooks), 0)
            self.assertEqual(len(arrow_mod.model._forward_pre_hooks), 0)
            self.assertEqual(created, [])

    def test_job_manager_streams_events_and_cancels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "track.wav"
            out_dir = tmp_p / "out"
            jobs_helpers.write_wav(audio)
            cache = desktop_models.ModelSessionCache()
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
            created: list[dict] = []
            jm = desktop_jobs.JobManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            self.assertIsNone(jm.get_active_job())
            self.assertIsNone(jm.cancel_job("missing"))
            with self.assertRaises(ValueError):
                jm.start_job(audio_path=str(audio), output_dir="", settings={})

            snap = jm.start_job(
                audio_path=str(audio),
                output_dir=str(out_dir),
                settings={"preset": "default"},
            )
            q = jm.subscribe(snap["job_id"])
            assert q is not None
            events: list[tuple[str, dict]] = []
            while True:
                item = q.get(timeout=5.0)
                if item is None:
                    break
                events.append(item)
            jm.unsubscribe(snap["job_id"], q)
            self.assertEqual(events[-1][0], "done")
            self.assertEqual(len(created), 1)
            self.assertIsNotNone(jm.get_job(snap["job_id"]))

            # Error path when audio missing.
            err_snap = jm.start_job(
                audio_path=str(tmp_p / "nope.wav"),
                output_dir=str(out_dir),
                settings={"preset": "default"},
            )
            eq = jm.subscribe(err_snap["job_id"])
            assert eq is not None
            err_events = []
            while True:
                item = eq.get(timeout=5.0)
                if item is None:
                    break
                err_events.append(item)
            self.assertEqual(err_events[-1][0], "error")

            # Mutual exclusion: busy check rejects overlapping start.
            busy_jm = desktop_jobs.JobManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
                is_other_busy=lambda: True,
            )
            with self.assertRaises(ValueError):
                busy_jm.start_job(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={"preset": "default"},
                )

    def test_job_manager_active_heartbeat_unsubscribe_and_cancel_races(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "track.wav"
            out_dir = tmp_p / "out"
            jobs_helpers.write_wav(audio)
            cache = desktop_models.ModelSessionCache()
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
            started = threading.Event()
            release = threading.Event()

            def _slow_gen(**kw):
                started.set()
                release.wait(timeout=5.0)
                return jobs_helpers.FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _slow_gen
            created: list[dict] = []
            jm = desktop_jobs.JobManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            self.assertIsNone(jm.subscribe("missing"))
            with self.assertRaises(ValueError):
                jm.start_job(audio_path="", output_dir=str(out_dir), settings={})

            snap1 = jm.start_job(
                audio_path=str(audio),
                output_dir=str(out_dir),
                settings={"preset": "default"},
            )
            job1_id = snap1["job_id"]
            self.assertTrue(started.wait(timeout=5.0))
            self.assertTrue(jm.is_running())
            active = jm.get_active_job()
            self.assertIsNotNone(active)
            assert active is not None
            self.assertEqual(active["job_id"], job1_id)

            with self.assertRaises(ValueError):
                jm.start_job(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={"preset": "default"},
                )

            q_hb = jm.subscribe(job1_id)
            q_drop = jm.subscribe(job1_id)
            assert q_hb is not None and q_drop is not None
            jm.unsubscribe(job1_id, q_drop)

            saw_heartbeat = False
            for _ in range(10):
                ev = q_hb.get(timeout=3.0)
                assert ev is not None
                if ev[0] == "heartbeat":
                    saw_heartbeat = True
                    break
            self.assertTrue(saw_heartbeat)

            # Cancel Job 1 while it still holds _exec_lock; second cancel hits non-running path.
            jm.cancel_job(job1_id)
            again = jm.cancel_job(job1_id)
            self.assertIsNotNone(again)
            assert again is not None
            self.assertEqual(again["status"], "cancelled")

            q_done = jm.subscribe(job1_id)
            assert q_done is not None
            self.assertEqual(q_done.get(timeout=1.0)[0], "cancelled")
            self.assertIsNone(q_done.get(timeout=1.0))

            # Start Job 2 while Job 1 still holds _exec_lock, cancel Job 2 before it enters.
            snap2 = jm.start_job(
                audio_path=str(audio),
                output_dir=str(out_dir),
                settings={"preset": "default"},
            )
            job2_id = snap2["job_id"]
            jm.cancel_job(job2_id)
            release.set()

            # Wait for both worker threads to unwind cleanly.
            deadline = threading.Event()
            for _ in range(40):
                if not jm.is_running():
                    break
                deadline.wait(0.05)

            # Cancel during register_media (after execute_single_generation's last check).
            _, bt_post, gen_post = jobs_helpers.make_fake_deps()
            post_created: list[dict] = []
            active_id_holder: list[str] = []
            jm_post: desktop_jobs.JobManager

            def _cancel_on_register(path: str | pathlib.Path) -> str:
                if active_id_holder:
                    jm_post.cancel_job(active_id_holder[0])
                return f"/api/media/{pathlib.Path(path).name}"

            jm_post = desktop_jobs.JobManager(
                desktop_models.ModelSessionCache(),
                _cancel_on_register,
                post_created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_post,
                generator_mod=gen_post,
            )
            snap3 = jm_post.start_job(
                audio_path=str(audio),
                output_dir=str(out_dir),
                settings={"preset": "default"},
            )
            active_id_holder.append(snap3["job_id"])
            q3 = jm_post.subscribe(snap3["job_id"])
            assert q3 is not None
            while q3.get(timeout=5.0) is not None:
                pass
            self.assertEqual(post_created, [])

    def test_job_manager_preserves_prior_bpm_across_stages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "bpm.wav"
            out_dir = tmp_p / "out"
            jobs_helpers.write_wav(audio)

            def _fake_exec(**kw):
                kw["on_stage"]("beats", 0.3, "Tracking", 132.5)
                kw["on_stage"]("stage1", 0.5, "Timing", None)
                return {
                    "id": "chart1",
                    "title": "bpm",
                    "bpm": 132.5,
                    "saved": True,
                }

            created: list[dict] = []
            jm = desktop_jobs.JobManager(
                desktop_models.ModelSessionCache(),
                lambda p: str(p),
                created.append,
            )
            with mock.patch.object(
                jobs_exec,
                "execute_single_generation",
                side_effect=_fake_exec,
                autospec=True,
            ):
                snap = jm.start_job(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={"preset": "default"},
                )
                q = jm.subscribe(snap["job_id"])
                assert q is not None
                events: list[tuple[str, dict]] = []
                while True:
                    ev = q.get(timeout=5.0)
                    if ev is None:
                        break
                    events.append(ev)
            self.assertEqual(events[-1][0], "done")
            self.assertEqual(events[-1][1]["bpm"], 132.5)
            self.assertEqual(len(created), 1)

    def test_studio_cancel_mid_model_download_then_retry_completes_without_freezing(
        self,
    ) -> None:
        s1_bytes = b"stage1-checkpoint-payload" * 4096
        s2_bytes = b"stage2-checkpoint-payload" * 4096
        s1_sha = hashlib.sha256(s1_bytes).hexdigest()
        s2_sha = hashlib.sha256(s2_bytes).hexdigest()

        first_req_stalled = threading.Event()
        release_first_req = threading.Event()
        req_count = {"s1": 0}
        count_lock = threading.Lock()

        class _FlakyModelMirror(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path.endswith("/s1.pt"):
                    with count_lock:
                        req_count["s1"] += 1
                        attempt = req_count["s1"]
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(s1_bytes)))
                    self.end_headers()
                    try:
                        if attempt == 1:
                            # First attempt stalls mid-download so user cancels here.
                            self.wfile.write(s1_bytes[:4096])
                            self.wfile.flush()
                            first_req_stalled.set()
                            release_first_req.wait(timeout=10.0)
                        else:
                            self.wfile.write(s1_bytes)
                            self.wfile.flush()
                    except OSError:
                        return
                    return
                if self.path.endswith("/s2.pt"):
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(s2_bytes)))
                    self.end_headers()
                    try:
                        self.wfile.write(s2_bytes)
                        self.wfile.flush()
                    except OSError:
                        return
                    return
                self.send_response(404)
                self.end_headers()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FlakyModelMirror)
        port = srv.server_address[1]
        threading.Thread(
            target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        ).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = pathlib.Path(tmp)
                root = tmp_p / "portable"
                pdir = root / "app" / "configs" / "generation"
                pdir.mkdir(parents=True)
                (pdir / "fast.json").write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "name": "fast",
                            "version": "v1",
                            "description": "Fast retry test",
                            "stage1": {
                                "models": [
                                    {
                                        "path": "models/release/s1.pt",
                                        "weight": 1.0,
                                        "sha256": s1_sha,
                                    }
                                ]
                            },
                            "stage2": {
                                "models": [
                                    {
                                        "path": "models/release/s2.pt",
                                        "weight": 1.0,
                                        "sha256": s2_sha,
                                    }
                                ]
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                audio = tmp_p / "song.wav"
                jobs_helpers.write_wav(audio)
                pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
                created: list[dict] = []
                jm = desktop_jobs.JobManager(
                    desktop_models.ModelSessionCache(),
                    lambda p: f"/api/media/{pathlib.Path(p).name}",
                    created.append,
                    app_root=root,
                    preview_dir=tmp_p / "previews",
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )
                env = {
                    presets.APP_ROOT_ENV_VAR: str(root),
                    presets.PRESETS_ENV_VAR: str(pdir),
                    "STEPCOVNET_WEIGHTS_BASE_URL": f"http://127.0.0.1:{port}",
                }
                with mock.patch.dict(os.environ, env, clear=False):
                    # 1. Start generation; wait until it stalls mid-download of s1.pt.
                    j1 = jm.start_job(
                        audio_path=str(audio),
                        output_dir="",
                        settings={"preset": "fast", "force_cpu": True},
                    )
                    self.assertTrue(first_req_stalled.wait(timeout=5.0))

                    # 2. Cancel midway through downloading models.
                    jm.cancel_job(j1["job_id"])

                    # 3. Immediately retry — must NOT freeze at "Starting".
                    t0 = time.monotonic()
                    j2 = jm.start_job(
                        audio_path=str(audio),
                        output_dir="",
                        settings={"preset": "fast", "force_cpu": True},
                    )
                    q2 = jm.subscribe(j2["job_id"])
                    assert q2 is not None
                    events2: list[tuple[str, dict]] = []
                    while True:
                        ev = q2.get(timeout=5.0)
                        if ev is None:
                            break
                        events2.append(ev)
                    elapsed = time.monotonic() - t0
                    self.assertLess(elapsed, 3.0)
                    self.assertEqual(events2[-1][0], "done")
                    self.assertEqual(len(created), 1)
                    self.assertEqual(created[0]["preset"], "fast")
        finally:
            release_first_req.set()
            srv.shutdown()
            srv.server_close()

    def test_retry_while_previous_job_unwinding_reports_waiting_and_is_cancellable(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "wait.wav"
            jobs_helpers.write_wav(audio)
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
            in_first = threading.Event()
            release_first = threading.Event()
            calls = {"n": 0}

            def _gen(**kw):
                calls["n"] += 1
                if calls["n"] == 1:
                    in_first.set()
                    release_first.wait(timeout=5.0)
                return jobs_helpers.FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _gen
            created: list[dict] = []
            jm = desktop_jobs.JobManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                preview_dir=tmp_p / "previews",
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )

            j1 = jm.start_job(
                audio_path=str(audio),
                output_dir="",
                settings={"preset": "default"},
            )
            self.assertTrue(in_first.wait(timeout=5.0))
            jm.cancel_job(j1["job_id"])

            # Start Job 2 while Job 1 is still inside an uninterruptible call.
            j2 = jm.start_job(
                audio_path=str(audio),
                output_dir="",
                settings={"preset": "default"},
            )
            q2 = jm.subscribe(j2["job_id"])
            assert q2 is not None
            saw_waiting = False
            for _ in range(20):
                ev = q2.get(timeout=3.0)
                assert ev is not None
                if "Waiting for previous run to stop" in str(ev[1].get("message", "")):
                    saw_waiting = True
                    break
            self.assertTrue(saw_waiting)

            # Cancelling Job 2 while waiting aborts it without blocking on Job 1.
            jm.cancel_job(j2["job_id"])
            while q2.get(timeout=3.0) is not None:
                pass

            # Starting Job 3, confirming it waits on Job 1, then releasing Job 1
            # lets Job 3 acquire the lock cleanly and finish.
            j3 = jm.start_job(
                audio_path=str(audio),
                output_dir="",
                settings={"preset": "default"},
            )
            q3 = jm.subscribe(j3["job_id"])
            assert q3 is not None
            saw_waiting3 = False
            events3: list[tuple[str, dict]] = []
            for _ in range(20):
                ev = q3.get(timeout=3.0)
                assert ev is not None
                events3.append(ev)
                if "Waiting for previous run to stop" in str(ev[1].get("message", "")):
                    saw_waiting3 = True
                    break
            self.assertTrue(saw_waiting3)
            release_first.set()
            while True:
                ev = q3.get(timeout=5.0)
                if ev is None:
                    break
                events3.append(ev)
            self.assertEqual(events3[-1][0], "done")
            self.assertEqual(len(created), 1)

    def test_job_manager_on_chart_created_error_and_cancel_races(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "persist_err.wav"
            jobs_helpers.write_wav(audio)
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()

            def _boom_record(_chart: dict) -> None:
                raise OSError("disk full")

            # JobManager must emit terminal "error" + None sentinel (never hang SSE).
            jm = desktop_jobs.JobManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                _boom_record,
                preview_dir=tmp_p / "previews",
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            snap = jm.start_job(
                audio_path=str(audio), output_dir="", settings={"preset": "default"}
            )
            q = jm.subscribe(snap["job_id"])
            assert q is not None
            events: list[tuple[str, dict]] = []
            while True:
                ev = q.get(timeout=5.0)
                if ev is None:
                    break
                events.append(ev)
            self.assertEqual(events[-1][0], "error")
            self.assertIn("disk full", str(events[-1][1].get("error")))
            self.assertFalse(jm.is_running())

            # Cancel during on_chart_created (plain return & raise).
            for should_raise in (False, True):
                pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
                holder: dict[str, str] = {}
                jm_holder: list[desktop_jobs.JobManager] = []

                def _cancel_in_record(
                    _chart: dict,
                    *,
                    _raise: bool = should_raise,
                    _h: dict[str, str] = holder,
                    _jm: list[desktop_jobs.JobManager] = jm_holder,
                ) -> None:
                    _jm[0].cancel_job(_h["id"])
                    if _raise:
                        raise RuntimeError("cancelled persist")

                jm_c = desktop_jobs.JobManager(
                    desktop_models.ModelSessionCache(),
                    lambda p: f"/api/media/{pathlib.Path(p).name}",
                    _cancel_in_record,
                    preview_dir=tmp_p / "previews",
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )
                jm_holder.append(jm_c)
                snap_c = jm_c.start_job(
                    audio_path=str(audio),
                    output_dir="",
                    settings={"preset": "default"},
                )
                holder["id"] = snap_c["job_id"]
                q_c = jm_c.subscribe(snap_c["job_id"])
                assert q_c is not None
                evs_c: list[tuple[str, dict]] = []
                while True:
                    ev = q_c.get(timeout=5.0)
                    if ev is None:
                        break
                    evs_c.append(ev)
                self.assertEqual(evs_c[-1][0], "cancelled")

    def test_submodule_public_api_and_facade_parity(self) -> None:
        self.assertIs(desktop_jobs.JobCancelledError, jobs_models.JobCancelledError)
        self.assertIs(desktop_jobs.STAGE_DEFS, jobs_models.STAGE_DEFS)
        self.assertIs(
            desktop_jobs.discover_audio_files, jobs_models.discover_audio_files
        )
        self.assertIs(desktop_jobs.resolve_warm_models, jobs_models.resolve_warm_models)
        self.assertIs(
            desktop_jobs.execute_single_generation, jobs_exec.execute_single_generation
        )
        self.assertIs(desktop_jobs.QueueManager, jobs_queue.QueueManager)

    def test_lazy_getattr_resolves_and_rejects_unknown(self) -> None:
        self.assertIsNotNone(desktop_jobs.__getattr__("runtime"))
        self.assertIsNotNone(desktop_jobs.runtime)
        with self.assertRaises(AttributeError):
            _ = desktop_jobs.__getattr__("no_such_module")

        # Default beat_tracking_mod=None / generator_mod=None resolve lazily.
        warm_cache = desktop_models.ModelSessionCache()
        warm_cache.put("fast||", "cpu", object(), object(), {})
        resolved = desktop_jobs.resolve_warm_models(
            warm_cache,
            {"force_cpu": True, "preset": "fast"},
        )
        self.assertEqual(resolved[3], "fast")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "song.wav"
            jobs_helpers.write_wav(audio)
            out_dir = tmp_p / "out"
            out_dir.mkdir()
            gen_mod = desktop_jobs.generator
            with mock.patch.object(
                gen_mod,
                "generate_output_data",
                return_value=jobs_helpers.FakeOutputData("LazyGen"),
                autospec=True,
            ):
                rec = desktop_jobs.execute_single_generation(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={
                        "force_cpu": True,
                        "preset": "fast",
                        "export_song_folder": False,
                    },
                    session_cache=warm_cache,
                    cancel_event=threading.Event(),
                    on_stage=lambda *_: None,
                    register_media=lambda p: f"/api/media/{pathlib.Path(p).name}",
                )
            self.assertTrue(rec["sm_path"].endswith(".sm"))

    def test_online_mode_routing_and_offline_engine_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "song.wav"
            jobs_helpers.write_wav(audio)
            out_dir = tmp_p / "out"
            out_dir.mkdir()
            cache = desktop_models.ModelSessionCache()
            created: list[dict[str, object]] = []
            jm = desktop_jobs.JobManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                preview_dir=tmp_p / "prev",
            )
            # Online mode without Turnstile token raises immediately.
            with self.assertRaisesRegex(ValueError, "verification"):
                jm.start_job(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={"run_mode": "online"},
                    turnstile_token="",
                )
            # Offline mode when engine is missing raises actionable error.
            with (
                mock.patch.object(
                    desktop_jobs.desktop_accel,
                    "is_offline_engine_installed",
                    return_value=False,
                    autospec=True,
                ),
                self.assertRaisesRegex(ValueError, "Offline AI engine"),
            ):
                jm.start_job(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={"run_mode": "offline"},
                )
            # Online mode with Turnstile token dispatches to execute_online_generation.
            fake_online_chart = {
                "id": "on1",
                "title": "OnlineSong",
                "bpm": 128.0,
                "sm_path": str(out_dir / "OnlineSong.sm"),
                "preset": "online",
            }
            with mock.patch.object(
                desktop_jobs.desktop_online_jobs,
                "execute_online_generation",
                return_value=fake_online_chart,
                autospec=True,
            ) as mock_online:
                snap = jm.start_job(
                    audio_path=str(audio),
                    output_dir=str(out_dir),
                    settings={"run_mode": "online"},
                    turnstile_token="valid-ts",
                )
                q = jm.subscribe(snap["job_id"])
                assert q is not None
                evs = []
                while True:
                    ev = q.get(timeout=5.0)
                    if ev is None:
                        break
                    evs.append(ev)
                self.assertEqual(evs[-1][0], "done")
                mock_online.assert_called_once()
                self.assertEqual(created[0]["id"], "on1")


if __name__ == "__main__":
    unittest.main()
