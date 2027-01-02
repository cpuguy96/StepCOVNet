from __future__ import annotations

import pathlib
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

from stepcovnet.core import download_cancel
from stepcovnet.desktop import accel as desktop_accel
from stepcovnet.desktop import jobs as desktop_jobs
from stepcovnet.desktop import jobs_queue
from stepcovnet.desktop import models as desktop_models
from tests.desktop import _jobs_test_helpers as jobs_helpers


class QueueManagerTest(unittest.TestCase):
    def test_queue_manager_sequential_reuse_retry_remove_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            a1 = tmp_p / "in" / "one.wav"
            a2 = tmp_p / "in" / "two.wav"
            out_dir = tmp_p / "out"
            jobs_helpers.write_wav(a1)
            jobs_helpers.write_wav(a2)
            cache = desktop_models.ModelSessionCache()
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
            created: list[dict] = []
            qm = jobs_queue.QueueManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            with self.assertRaises(ValueError):
                qm.start(settings={"preset": "default"}, output_dir="")

            sub = qm.subscribe()
            snap = qm.add_paths(
                [str(tmp_p / "in")], pack_name="MyPack", output_dir=str(out_dir)
            )
            self.assertEqual(len(snap["items"]), 2)
            first_id = snap["items"][0]["id"]
            qm.remove_item(first_id)
            self.assertEqual(len(qm.snapshot()["items"]), 1)

            qm.add_paths([str(a1)])
            qm.start(settings={"preset": "default"})
            final_snap = None
            for _ in range(50):
                cur = sub.get(timeout=5.0)
                if (
                    cur["status"] == "idle"
                    and cur["items"]
                    and all(i["status"] == "done" for i in cur["items"])
                ):
                    final_snap = cur
                    break
            qm.unsubscribe(sub)
            self.assertIsNotNone(final_snap)
            assert final_snap is not None
            self.assertEqual(len(created), 2)
            # Warm cache reused across both queue items!
            self.assertEqual(bt_stub.load_onset_model_auto.call_count, 1)
            self.assertEqual(gen_stub.load_arrow_model_auto.call_count, 1)

            item_id = final_snap["items"][0]["id"]
            self.assertEqual(qm.retry_item(item_id)["items"][0]["status"], "queued")
            self.assertEqual(qm.pause()["status"], "idle")
            self.assertEqual(qm.cancel()["status"], "cancelled")
            self.assertEqual(qm.clear()["items"], [])

            # Mutual exclusion: busy check rejects overlapping start.
            busy_qm = jobs_queue.QueueManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
                is_other_busy=lambda: True,
            )
            with self.assertRaises(ValueError):
                busy_qm.start(settings={"preset": "default"}, output_dir=str(out_dir))

    def test_queue_manager_pause_resume_cancel_clear_and_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            a1 = tmp_p / "in" / "one.wav"
            a2 = tmp_p / "in" / "two.wav"
            out_dir = tmp_p / "out"
            jobs_helpers.write_wav(a1)
            jobs_helpers.write_wav(a2)

            cache = desktop_models.ModelSessionCache()
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
            started = threading.Event()
            release = threading.Event()

            def _gated_gen(**kw):
                started.set()
                release.wait(timeout=5.0)
                return jobs_helpers.FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _gated_gen
            created: list[dict] = []
            qm = jobs_queue.QueueManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            self.assertFalse(qm.is_running())
            sub = qm.subscribe()
            qm.unsubscribe(sub)
            qm.unsubscribe(sub)

            qm.add_paths([str(a1), str(a2)], output_dir=str(out_dir))
            qm.start(settings={"preset": "default"}, pack_name="PackA")
            self.assertTrue(started.wait(timeout=5.0))
            self.assertTrue(qm.is_running())

            # Pause while running, resume while worker still alive, then pause again.
            self.assertEqual(qm.pause()["status"], "paused")
            self.assertEqual(
                qm.start(settings={"preset": "default"})["status"], "running"
            )
            self.assertEqual(qm.pause()["status"], "paused")
            release.set()

            jobs_helpers.wait_until_queue_stopped(qm, max_steps=60)
            self.assertFalse(qm.is_running())
            paused_snap = qm.snapshot()
            self.assertEqual(paused_snap["status"], "paused")
            self.assertEqual(paused_snap["items"][0]["status"], "done")
            self.assertEqual(paused_snap["items"][1]["status"], "queued")
            # Non-matching retry_item scans all items without mutating.
            qm.retry_item("nonexistent-item")

            # Clear while running keeps active item; cancel stops mid-run item and loop.
            started.clear()
            release.clear()
            qm2 = jobs_queue.QueueManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            qm2.add_paths([str(a1), str(a2)], output_dir=str(out_dir))
            qm2.start(settings={"preset": "default"})
            self.assertTrue(started.wait(timeout=5.0))
            cleared_snap = qm2.clear()
            self.assertEqual(len(cleared_snap["items"]), 1)
            self.assertEqual(cleared_snap["status"], "running")
            qm2.cancel()
            self.assertFalse(qm2.is_running())
            release.set()
            worker = qm2._worker  # noqa: SLF001
            if worker is not None:
                worker.join(timeout=3.0)
            cancelled_snap = qm2.snapshot()
            self.assertEqual(cancelled_snap["status"], "cancelled")
            self.assertEqual(cancelled_snap["items"][0]["status"], "cancelled")

            # Error path inside QueueManager._run_loop marks item failed.
            _, bt_err, gen_err = jobs_helpers.make_fake_deps()
            gen_err.generate_output_data.side_effect = RuntimeError("queue boom")
            qm_err = jobs_queue.QueueManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_err,
                generator_mod=gen_err,
            )
            qm_err.add_paths([str(a1)], output_dir=str(out_dir))
            qm_err.start(settings={"preset": "default"})
            jobs_helpers.wait_until_queue_stopped(qm_err, max_steps=60)
            err_snap = qm_err.snapshot()
            self.assertEqual(err_snap["items"][0]["status"], "error")
            self.assertIn("queue boom", err_snap["items"][0]["error"])

    def test_queue_aux_model_eviction_and_start_during_eviction_race(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            a1 = root / "song1.mp3"
            a2 = root / "song2.mp3"
            a1.write_bytes(b"a1")
            a2.write_bytes(b"a2")
            out_dir = root / "out"
            out_dir.mkdir()

            cache = desktop_models.ModelSessionCache()
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()

            # QueueManager passes evict_aux_models=False per item, evicts once on
            # exit, and re-enters the loop if start() arrives during final eviction.
            evicting_started = threading.Event()
            release_evict = threading.Event()
            q_evict_calls: list[bool] = []

            def _evict_hook(*, evict: bool = True) -> None:
                q_evict_calls.append(bool(evict))
                if evict and q_evict_calls.count(True) == 1:
                    evicting_started.set()
                    release_evict.wait(timeout=5.0)

            created: list[dict] = []
            qm = jobs_queue.QueueManager(
                cache,
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            with mock.patch.object(
                desktop_models,
                "release_aux_feature_models",
                side_effect=_evict_hook,
                autospec=True,
            ):
                qm.add_paths([str(a1)], output_dir=str(out_dir))
                qm.start(settings={"preset": "default"})
                self.assertTrue(evicting_started.wait(timeout=5.0))
                # Enqueue & start a second song while worker is inside final eviction.
                qm.add_paths([str(a2)], output_dir=str(out_dir))
                qm.start(settings={"preset": "default"})
                release_evict.set()
                jobs_helpers.wait_until_queue_stopped(qm)

            snap = qm.snapshot()
            self.assertEqual(snap["status"], "idle")
            self.assertEqual([it["status"] for it in snap["items"]], ["done", "done"])
            self.assertEqual(q_evict_calls, [False, True, False, True])

    def test_queue_cancel_then_restart_does_not_uncancel_old_worker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            a1 = tmp_p / "one.wav"
            a2 = tmp_p / "two.wav"
            out_dir = tmp_p / "out"
            jobs_helpers.write_wav(a1)
            jobs_helpers.write_wav(a2)
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
            in_first = threading.Event()
            release_first = threading.Event()
            seen_titles: list[str] = []

            def _gen(**kw):
                seen_titles.append(kw["song_title"])
                if len(seen_titles) == 1:
                    in_first.set()
                    release_first.wait(timeout=5.0)
                    # Simulate raising after cancel_event triggered.
                    raise RuntimeError("interrupted by cancel")
                return jobs_helpers.FakeOutputData(kw["song_title"])

            gen_stub.generate_output_data.side_effect = _gen
            created: list[dict] = []
            qm = jobs_queue.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            qm.add_paths([str(a1), str(a2)], output_dir=str(out_dir))
            qm.start(settings={"preset": "default"})
            self.assertTrue(in_first.wait(timeout=5.0))

            # Cancel old run, immediately start new run while old worker unwinds.
            qm.cancel()
            qm.start(settings={"preset": "default"})
            release_first.set()
            jobs_helpers.wait_until_queue_stopped(qm, require_idle=True)

            snap = qm.snapshot()
            self.assertEqual(snap["status"], "idle")
            self.assertEqual(snap["items"][0]["status"], "cancelled")
            self.assertEqual(snap["items"][1]["status"], "done")
            self.assertEqual(len(created), 1)

    def test_queue_cancel_retry_same_item_and_shared_exec_lock_with_job_manager(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            a1 = tmp_p / "retry_same.wav"
            out_dir = tmp_p / "out"
            jobs_helpers.write_wav(a1)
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
            shared_lock = threading.Lock()
            qm = jobs_queue.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
                exec_lock=shared_lock,
            )
            snap0 = qm.add_paths([str(a1)], output_dir=str(out_dir))
            item_id = snap0["items"][0]["id"]
            qm.start(settings={"preset": "default"})
            self.assertTrue(in_first.wait(timeout=5.0))

            # retry_item while item is actively running is ignored.
            self.assertEqual(qm.retry_item(item_id)["items"][0]["status"], "running")

            # Cancel immediately marks item cancelled, then retry + start launches W2
            # which waits for W1 on shared_lock without W1 clobbering W2's item!
            cancelled_snap = qm.cancel()
            self.assertEqual(cancelled_snap["items"][0]["status"], "cancelled")
            qm.retry_item(item_id)
            qm.start(settings={"preset": "default"})

            saw_waiting = False
            deadline = threading.Event()
            for _ in range(40):
                cur = qm.snapshot()
                if "Waiting for previous run to stop" in cur["items"][0]["message"]:
                    saw_waiting = True
                    break
                deadline.wait(0.05)
            self.assertTrue(saw_waiting)

            release_first.set()
            jobs_helpers.wait_until_queue_stopped(qm, require_idle=True)
            final = qm.snapshot()
            self.assertEqual(final["items"][0]["status"], "done")
            self.assertEqual(len(created), 1)

            # Shared exec_lock also serializes JobManager cancel -> immediate QueueManager start.
            in_job = threading.Event()
            release_job = threading.Event()
            overlap_detected: list[bool] = []
            active_flag = {"count": 0}
            flag_lock = threading.Lock()

            def _track_overlap(**kw):
                with flag_lock:
                    active_flag["count"] += 1
                    if active_flag["count"] > 1:
                        overlap_detected.append(True)
                try:
                    if not in_job.is_set():
                        in_job.set()
                        release_job.wait(timeout=5.0)
                    return jobs_helpers.FakeOutputData(kw["song_title"])
                finally:
                    with flag_lock:
                        active_flag["count"] -= 1

            gen_stub.generate_output_data.side_effect = _track_overlap
            jm_shared = desktop_jobs.JobManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                preview_dir=tmp_p / "previews",
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
                exec_lock=shared_lock,
            )
            j1 = jm_shared.start_job(
                audio_path=str(a1), output_dir="", settings={"preset": "default"}
            )
            self.assertTrue(in_job.wait(timeout=5.0))
            jm_shared.cancel_job(j1["job_id"])

            qm.retry_item(item_id)
            qm.start(settings={"preset": "default"})
            time.sleep(0.1)
            release_job.set()
            jobs_helpers.wait_until_queue_stopped(qm, require_idle=True)
            self.assertEqual(overlap_detected, [])
            self.assertEqual(qm.snapshot()["items"][0]["status"], "done")

    def test_queue_cancel_allows_immediate_studio_start_and_skips_overlapping_aux_evict(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            a1 = tmp_p / "overlap.wav"
            out_dir = tmp_p / "out"
            jobs_helpers.write_wav(a1)
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()

            in_queue = threading.Event()
            release_queue = threading.Event()
            overlap_detected: list[bool] = []
            active_flag = {"count": 0}
            flag_lock = threading.Lock()

            def _track_overlap(**kw):
                with flag_lock:
                    active_flag["count"] += 1
                    if active_flag["count"] > 1:
                        overlap_detected.append(True)
                try:
                    if not in_queue.is_set():
                        in_queue.set()
                        release_queue.wait(timeout=5.0)
                    return jobs_helpers.FakeOutputData(kw["song_title"])
                finally:
                    with flag_lock:
                        active_flag["count"] -= 1

            gen_stub.generate_output_data.side_effect = _track_overlap
            created: list[dict] = []
            shared_lock = threading.Lock()
            qm = jobs_queue.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
                exec_lock=shared_lock,
            )
            jm = desktop_jobs.JobManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                created.append,
                preview_dir=tmp_p / "previews",
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
                exec_lock=shared_lock,
            )

            evict_calls: list[bool] = []
            with mock.patch.object(
                desktop_models,
                "release_aux_feature_models",
                side_effect=lambda *, evict=True: evict_calls.append(bool(evict)),
                autospec=True,
            ):
                qm.add_paths([str(a1)], output_dir=str(out_dir))
                qm.start(settings={"preset": "default"})
                self.assertTrue(in_queue.wait(timeout=5.0))

                # Cancel Queue -> is_running() drops immediately so Studio can start
                # right away and serialize safely on shared_lock.
                qm.cancel()
                self.assertFalse(qm.is_running())

                j_snap = jm.start_job(
                    audio_path=str(a1),
                    output_dir="",
                    settings={"preset": "default"},
                )
                q_job = jm.subscribe(j_snap["job_id"])
                assert q_job is not None
                release_queue.set()
                events: list[tuple[str, dict]] = []
                while True:
                    ev = q_job.get(timeout=5.0)
                    if ev is None:
                        break
                    events.append(ev)
                self.assertEqual(events[-1][0], "done")
                self.assertEqual(overlap_detected, [])

                # Verify QueueManager skips final evict=True when shared_lock is held.
                evict_calls.clear()
                in_q2 = threading.Event()
                rel_q2 = threading.Event()

                def _gen2(**kw):
                    in_q2.set()
                    rel_q2.wait(timeout=5.0)
                    return jobs_helpers.FakeOutputData(kw["song_title"])

                gen_stub.generate_output_data.side_effect = _gen2
                qm_ev = jobs_queue.QueueManager(
                    desktop_models.ModelSessionCache(),
                    lambda p: f"/api/media/{pathlib.Path(p).name}",
                    created.append,
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                    exec_lock=shared_lock,
                )
                # Hold shared_lock while worker exits by letting worker hit cancel before lock.
                shared_lock.acquire()
                try:
                    qm_ev.add_paths([str(a1)], output_dir=str(out_dir))
                    qm_ev.start(settings={"preset": "default"})
                    time.sleep(0.08)
                    qm_ev.cancel()
                    worker = qm_ev._worker  # noqa: SLF001
                    if worker is not None:
                        worker.join(timeout=3.0)
                finally:
                    shared_lock.release()
                self.assertNotIn(True, evict_calls)

    def test_queue_on_chart_created_error_and_offline_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "persist_err.wav"
            out_dir = tmp_p / "out"
            jobs_helpers.write_wav(audio)
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()

            def _boom_record(_chart: dict) -> None:
                raise OSError("disk full")

            qm = jobs_queue.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                _boom_record,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            qm.add_paths([str(audio)], output_dir=str(out_dir))
            qm.start(settings={"preset": "default"})
            worker = qm._worker  # noqa: SLF001
            if worker is not None:
                worker.join(timeout=5.0)
            q_snap = qm.snapshot()
            self.assertEqual(q_snap["items"][0]["status"], "error")
            self.assertIn("disk full", str(q_snap["items"][0]["error"]))

            # QueueManager rejects both missing offline engine and online run_mode.
            qm_guard = jobs_queue.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                lambda _c: None,
            )
            with (
                mock.patch.object(
                    desktop_accel,
                    "is_offline_engine_installed",
                    return_value=False,
                    autospec=True,
                ),
                self.assertRaisesRegex(ValueError, "Offline AI engine"),
            ):
                qm_guard.start(
                    settings={"run_mode": "offline"}, output_dir=str(out_dir)
                )
            with self.assertRaisesRegex(ValueError, "Offline mode"):
                qm_guard.start(settings={"run_mode": "online"}, output_dir=str(out_dir))

    def test_queue_worker_handover_and_completed_chart_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            audio = tmp_p / "edge.wav"
            out_dir = tmp_p / "out"
            jobs_helpers.write_wav(audio)

            # Non-owner _on_stage, cancel after exec, cancel in on_chart_created,
            # DownloadCancelledError on owned item, and replaced-worker exit.
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
            qm_ref: list[jobs_queue.QueueManager] = []

            class _CancellingOutputData(jobs_helpers.FakeOutputData):
                @property
                def beat_grid(self) -> types.SimpleNamespace:  # type: ignore[override]
                    qm_ref[0].cancel()
                    return types.SimpleNamespace(bpm=120.0)

                @beat_grid.setter
                def beat_grid(self, _value: object) -> None:
                    return

            gen_stub.generate_output_data.side_effect = lambda **kw: (
                _CancellingOutputData(kw["song_title"])
            )
            qm1 = jobs_queue.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                lambda _c: None,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            qm_ref.append(qm1)
            qm1.add_paths([str(audio)], output_dir=str(out_dir))
            qm1.start(settings={"preset": "default"})
            worker = qm1._worker  # noqa: SLF001
            if worker is not None:
                worker.join(timeout=5.0)
            self.assertEqual(qm1.snapshot()["items"][0]["status"], "cancelled")

            # Cancel inside on_chart_created hits post-record check AND cancelled Exception skip.
            for raise_in_rec in (False, True):
                pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
                qm2_ref: list[jobs_queue.QueueManager] = []

                def _record_cancel(
                    _c: dict,
                    *,
                    _ref: list[jobs_queue.QueueManager] = qm2_ref,
                    _boom: bool = raise_in_rec,
                ) -> None:
                    _ref[0].cancel()
                    if _boom:
                        raise RuntimeError("cancelled persist")

                qm2 = jobs_queue.QueueManager(
                    desktop_models.ModelSessionCache(),
                    lambda p: f"/api/media/{pathlib.Path(p).name}",
                    _record_cancel,
                    pretrained_mod=pretrained_stub,
                    beat_tracking_mod=bt_stub,
                    generator_mod=gen_stub,
                )
                qm2_ref.append(qm2)
                qm2.add_paths([str(audio)], output_dir=str(out_dir))
                qm2.start(settings={"preset": "default"})
                worker = qm2._worker  # noqa: SLF001
                if worker is not None:
                    worker.join(timeout=5.0)
                self.assertEqual(qm2.snapshot()["items"][0]["status"], "cancelled")

            # DownloadCancelledError while item is still owned flips item to cancelled.
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
            gen_stub.generate_output_data.side_effect = (
                download_cancel.DownloadCancelledError("net cancel")
            )
            qm3 = jobs_queue.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                lambda _c: None,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            qm3.add_paths([str(audio)], output_dir=str(out_dir))
            qm3.start(settings={"preset": "default"})
            worker = qm3._worker  # noqa: SLF001
            if worker is not None:
                worker.join(timeout=5.0)
            self.assertEqual(qm3.snapshot()["items"][0]["status"], "cancelled")

            # Replaced worker exit: W1 pauses in on_chart_created (after releasing _exec_lock),
            # W2 completes and clears _worker, then W1 unwinds and skips final aux eviction.
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
            w1_in_rec = threading.Event()
            w1_rel_rec = threading.Event()
            rec_calls = {"n": 0}

            def _rec_handover(_chart: dict) -> None:
                rec_calls["n"] += 1
                if rec_calls["n"] == 1:
                    w1_in_rec.set()
                    w1_rel_rec.wait(timeout=5.0)

            qm4 = jobs_queue.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                _rec_handover,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            audio2 = tmp_p / "edge2.wav"
            jobs_helpers.write_wav(audio2)
            qm4.add_paths([str(audio), str(audio2)], output_dir=str(out_dir))
            qm4.start(settings={"preset": "default"})
            w1_thread = qm4._worker  # noqa: SLF001
            self.assertTrue(w1_in_rec.wait(timeout=5.0))
            qm4.cancel()
            qm4.start(settings={"preset": "default"})
            w2_thread = qm4._worker  # noqa: SLF001
            if w2_thread is not None:
                w2_thread.join(timeout=5.0)
            w1_rel_rec.set()
            if w1_thread is not None:
                w1_thread.join(timeout=5.0)
            self.assertEqual(qm4.snapshot()["items"][1]["status"], "done")

            # Cancelled before "Waiting..." message update when lock is held.
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
            shared_lock = threading.Lock()
            qm5 = jobs_queue.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                lambda _c: None,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
                exec_lock=shared_lock,
            )
            shared_lock.acquire()
            try:
                orig_acquire = shared_lock.acquire

                class _CancelOnAcquireLock:
                    def acquire(
                        self, blocking: bool = True, timeout: float = -1.0
                    ) -> bool:
                        if not blocking:
                            qm5.cancel()
                            return False
                        return orig_acquire(blocking=False)

                    def release(self) -> None:
                        shared_lock.release()

                qm5._exec_lock = _CancelOnAcquireLock()  # type: ignore[assignment]  # noqa: SLF001
                qm5.add_paths([str(audio)], output_dir=str(out_dir))
                qm5.start(settings={"preset": "default"})
                worker = qm5._worker  # noqa: SLF001
                if worker is not None:
                    worker.join(timeout=5.0)
            finally:
                shared_lock.release()
            self.assertEqual(qm5.snapshot()["items"][0]["status"], "cancelled")

            # Completed-chart lookup/update/discard helpers cover both hit and miss paths.
            pretrained_stub, bt_stub, gen_stub = jobs_helpers.make_fake_deps()
            qm6 = jobs_queue.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                lambda _c: None,
                pretrained_mod=pretrained_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
            )
            qm6.add_paths([str(audio)], output_dir=str(out_dir))
            self.assertIsNone(qm6.get_completed_chart("missing"))
            self.assertFalse(qm6.update_completed_chart({"id": ""}))
            self.assertFalse(qm6.update_completed_chart({"id": "missing"}))
            qm6.discard_completed_chart("missing")
            self.assertEqual(qm6.prune_missing_completed_charts(lambda _c: True), [])
            qm6.start(settings={"preset": "default"})
            worker6 = qm6._worker  # noqa: SLF001
            if worker6 is not None:
                worker6.join(timeout=5.0)
            done_item = qm6.snapshot()["items"][0]
            cid6 = str(done_item["chart_id"])
            self.assertIsNotNone(qm6.get_completed_chart(cid6))
            updated_payload = dict(done_item["chart"])
            updated_payload["title"] = "Polished Batch Title"
            self.assertTrue(qm6.update_completed_chart(updated_payload))
            fetched = qm6.get_completed_chart(cid6)
            assert fetched is not None
            self.assertEqual(fetched["title"], "Polished Batch Title")
            self.assertEqual(qm6.prune_missing_completed_charts(lambda _c: True), [])
            self.assertEqual(
                qm6.prune_missing_completed_charts(lambda _c: False), [cid6]
            )
            self.assertIsNone(qm6.get_completed_chart(cid6))
            # Re-run once to also cover discard_completed_chart on a live item.
            qm6.add_paths([str(audio)], output_dir=str(out_dir))
            qm6.start(settings={"preset": "default"})
            worker6b = qm6._worker  # noqa: SLF001
            if worker6b is not None:
                worker6b.join(timeout=5.0)
            cid6b = str(qm6.snapshot()["items"][-1]["chart_id"])
            qm6.discard_completed_chart(cid6b)
            self.assertIsNone(qm6.get_completed_chart(cid6b))
            # Thread-start failure rolls back queue status cleanly instead of sticking running.
            qm6.add_paths([str(audio)], output_dir=str(out_dir))
            with (
                mock.patch.object(
                    threading.Thread,
                    "start",
                    side_effect=RuntimeError("thread limit"),
                    autospec=True,
                ),
                self.assertRaises(RuntimeError),
            ):
                qm6.start(settings={"preset": "default"})
            self.assertEqual(qm6.snapshot()["status"], "idle")
            self.assertFalse(qm6.is_running())


if __name__ == "__main__":
    unittest.main()
