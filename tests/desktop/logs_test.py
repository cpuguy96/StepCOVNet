from __future__ import annotations

import io
import logging
import pathlib
import queue
import subprocess
import sys
import tempfile
import types
import typing
import unittest
import wave
from unittest import mock

from stepcovnet.desktop import accel as desktop_accel
from stepcovnet.desktop import jobs as desktop_jobs
from stepcovnet.desktop import jobs_exec
from stepcovnet.desktop import logs as desktop_logs
from stepcovnet.desktop import models as desktop_models


class DesktopLogBufferTest(unittest.TestCase):
    def test_append_redacts_token_strips_ansi_and_infers_levels(self) -> None:
        token = "secret-session-token-xyz"
        buf = desktop_logs.DesktopLogBuffer(max_entries=20, token_getter=lambda: token)
        self.assertEqual(buf.append("   \n\t "), [])

        entries = buf.append(
            f"\x1b[32mReady token={token}\x1b[0m\n"
            "UserWarning: slow cache\n"
            "Traceback (most recent call last):\n"
            "  File 'a.py', line 1\n",
            stream="stderr",
        )
        self.assertEqual(len(entries), 4)
        self.assertEqual(entries[0]["text"], "Ready token=[redacted]")
        self.assertEqual(entries[0]["level"], "info")
        self.assertEqual(entries[1]["level"], "warning")
        self.assertEqual(entries[2]["level"], "error")
        self.assertEqual(entries[3]["level"], "error")

        # Explicit level overrides inference and empty token_getter is safe.
        explicit = buf.append("custom note", stream="system", level="warning")
        self.assertEqual(explicit[0]["level"], "warning")

        plain_buf = desktop_logs.DesktopLogBuffer(max_entries=4)
        plain_buf.append("a\nb\nc\nd\ne")
        snap = plain_buf.snapshot()
        self.assertEqual(snap["total"], 5)
        self.assertEqual(len(snap["entries"]), 5)
        after = plain_buf.snapshot(after_seq=3)
        self.assertEqual([e["seq"] for e in after["entries"]], [4, 5])

    def test_progress_overwrite_clear_and_sse_subscription(self) -> None:
        buf = desktop_logs.DesktopLogBuffer(max_entries=32)
        buf.append("Starting download")
        sub, init_snap = buf.subscribe()
        self.assertEqual(init_snap["total"], 1)
        self.assertEqual(init_snap["last_seq"], 1)

        buf.append("10% |#---|", stream="stderr", replace_progress=True)
        buf.append("50% |###-|", stream="stderr", replace_progress=True)
        snap = buf.snapshot()
        self.assertEqual(len(snap["entries"]), 2)
        self.assertEqual(snap["entries"][-1]["text"], "50% |###-|")

        ev1 = sub.get_nowait()
        ev2 = sub.get_nowait()
        self.assertEqual(ev1[0], "log")
        self.assertEqual(ev2[1]["text"], "50% |###-|")

        # Overflowing a slow subscriber drops oldest instead of raising queue.Full.
        for i in range(desktop_logs._SUBSCRIBER_QUEUE_MAX + 5):
            buf.append(f"burst-{i}")
        self.assertEqual(sub.qsize(), desktop_logs._SUBSCRIBER_QUEUE_MAX)

        buf.clear()
        cleared_snap = buf.snapshot()
        self.assertEqual(cleared_snap["entries"], [])
        self.assertEqual(cleared_snap["total"], 0)
        # Drain to verify cleared event arrived at tail.
        last_ev = None
        while True:
            try:
                last_ev = sub.get_nowait()
            except queue.Empty:
                break
        assert last_ev is not None
        self.assertEqual(last_ev[0], "cleared")

        buf.unsubscribe(sub)
        buf.unsubscribe(sub)  # idempotent

    def test_install_console_capture_tees_and_handles_none_streams(self) -> None:
        buf = desktop_logs.DesktopLogBuffer()
        fake_out = io.StringIO()
        fake_err = io.StringIO()
        orig_out, orig_err = sys.stdout, sys.stderr
        try:
            sys.stdout = fake_out
            sys.stderr = fake_err
            handle = desktop_logs.install_console_capture(buf)
            self.assertEqual(sys.stdout.encoding, "utf-8")
            self.assertIsNotNone(sys.stdout.errors)
            self.assertTrue(sys.stdout.writable())
            self.assertFalse(sys.stdout.isatty())
            with self.assertRaises(io.UnsupportedOperation):
                sys.stdout.fileno()

            sys.stdout.write("")
            sys.stdout.write("hello ")
            sys.stdout.write("world\r\n")
            sys.stdout.write("   \n")
            sys.stderr.write("step 1\rstep 2\r   \r")
            sys.stdout.write("trailing partial")
            handle.uninstall()
            handle.uninstall()  # idempotent
        finally:
            sys.stdout = orig_out
            sys.stderr = orig_err

        self.assertIn("hello world", fake_out.getvalue())
        texts = [e["text"] for e in buf.snapshot()["entries"]]
        self.assertIn("hello world", texts)
        self.assertIn("step 2", texts)
        self.assertIn("trailing partial", texts)

        # Simulated pythonw.exe where stdout/stderr are None and external swap before uninstall.
        buf_none = desktop_logs.DesktopLogBuffer()
        try:
            sys.stdout = None  # type: ignore[assignment]
            sys.stderr = None  # type: ignore[assignment]
            h_none = desktop_logs.install_console_capture(buf_none)
            assert sys.stdout is not None
            self.assertFalse(sys.stdout.isatty())
            with self.assertRaises(io.UnsupportedOperation):
                sys.stdout.fileno()
            sys.stdout.write("windowed print\n")
            sys.stdout.flush()
            # Uninstall restores only streams still bound to this handle.
            other_out = io.StringIO()
            other_err = io.StringIO()
            sys.stdout = other_out
            sys.stderr = other_err
            h_none.uninstall()
            self.assertIs(sys.stdout, other_out)
            self.assertIs(sys.stderr, other_err)
        finally:
            sys.stdout = orig_out
            sys.stderr = orig_err

        self.assertEqual(
            [e["text"] for e in buf_none.snapshot()["entries"]],
            ["windowed print"],
        )

    def test_tee_stream_fileno_and_reentrancy_guard(self) -> None:
        buf = desktop_logs.DesktopLogBuffer()

        class _FilenoStream:
            encoding = "utf-8"
            errors = "strict"

            def isatty(self) -> bool:
                return True

            def fileno(self) -> int:
                return 42

            def write(self, s: str) -> int:
                return len(s)

            def flush(self) -> None:
                return None

        tee = desktop_logs._TeeStream(_FilenoStream(), buf, stream_name="stdout")  # type: ignore[arg-type]
        self.assertTrue(tee.isatty())
        self.assertEqual(tee.fileno(), 42)
        # Re-entrancy guard prevents recursive capture while busy.
        tee._local.busy = True
        self.assertEqual(tee.write("reentrant\n"), len("reentrant\n"))
        tee.flush()
        tee._local.busy = False
        self.assertEqual(buf.snapshot()["entries"], [])

        # Oversized single chunk without newline flushes cleanly at the pending cap.
        oversized = "x" * (desktop_logs._MAX_PENDING_CHARS + 16)
        tee.write(oversized)
        self.assertEqual(len(buf.snapshot()["entries"]), 1)

    def test_tqdm_leading_cr_and_flush_collapses_into_single_progress_line(
        self,
    ) -> None:
        buf = desktop_logs.DesktopLogBuffer()
        tee = desktop_logs._TeeStream(None, buf, stream_name="stderr")
        # Simulate tqdm: leading \r + text + flush(), repeated, ending with \n.
        tee.write("\r 69%|######    | 53.4M/77.3M")
        tee.flush()
        tee.write("\r 84%|########  | 64.8M/77.3M")
        tee.flush()
        tee.write("\r")
        tee.write("100%|##########| 77.3M/77.3M\n")
        tee.write("Post-download line\n")
        entries = buf.snapshot()["entries"]
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0]["text"], "100%|##########| 77.3M/77.3M")
        self.assertEqual(entries[1]["text"], "Post-download line")
        self.assertEqual(
            desktop_logs.infer_log_level("ValueError: bad input", stream="stderr"),
            "error",
        )
        self.assertEqual(
            desktop_logs.infer_log_level("no_error: 0", stream="stdout"),
            "info",
        )
        self.assertEqual(
            desktop_logs.infer_log_level(
                "RuntimeWarning: Beat This! failed: ValueError: 0 beats",
                stream="stderr",
            ),
            "warning",
        )
        # Warning arriving via flush() or \r after an unflushed \r stays non-progress.
        tee.write("\r 50%|#####     |")
        tee.write("RuntimeWarning: fallback triggered\n")
        tee.write("\r 70%|#######   |")
        tee.flush()
        tee.write("\rRuntimeWarning: flushed warn")
        tee.flush()
        tee.write("\r\x1b[33mWarning: ansi warn\x1b[0m")
        tee.flush()
        tee.write("\r 90%|######### |")
        tee.flush()
        self.assertTrue(
            any("fallback triggered" in e["text"] for e in buf.snapshot()["entries"])
        )
        self.assertTrue(
            any("flushed warn" in e["text"] for e in buf.snapshot()["entries"])
        )
        self.assertTrue(
            any(
                e["level"] == "warning" and "Warning: ansi warn" in e["text"]
                for e in buf.snapshot()["entries"]
            )
        )

    def test_logging_handler_capture_and_log_helpers(self) -> None:
        buf = desktop_logs.DesktopLogBuffer()
        # No-op helpers when buffer is None.
        desktop_logs.log_event(None, "ignored")
        desktop_logs.log_exception(None, "ignored", RuntimeError("nope"))

        # log_exception without and with traceback.
        desktop_logs.log_exception(buf, "NoTB", ValueError("plain"))
        try:
            raise RuntimeError("boom-with-tb")
        except RuntimeError as exc:
            desktop_logs.log_exception(buf, "WithTB", exc)
        texts = [e["text"] for e in buf.snapshot()["entries"]]
        self.assertTrue(any("NoTB: ValueError: plain" in t for t in texts))
        self.assertTrue(any("WithTB: RuntimeError: boom-with-tb" in t for t in texts))
        self.assertTrue(any("Traceback (most recent call last):" in t for t in texts))

        # install_console_capture attaches _DesktopLoggingHandler cleanly.
        buf2 = desktop_logs.DesktopLogBuffer()
        pkg_logger = logging.getLogger("stepcovnet")
        third = logging.getLogger("thirdparty.noisy")
        orig_pkg_level = pkg_logger.level
        orig_third_level = third.level
        pkg_logger.setLevel(logging.NOTSET)
        orig_out, orig_err = sys.stdout, sys.stderr
        handles: list[desktop_logs.ConsoleCaptureHandle] = []
        extra_sh: logging.StreamHandler[typing.Any] | None = None
        try:
            sys.stdout = io.StringIO()
            sys.stderr = io.StringIO()
            handle = desktop_logs.install_console_capture(buf2)
            handles.append(handle)
            # stepcovnet.* INFO is captured; third-party INFO is ignored; WARNING/ERROR captured.
            logging.getLogger("stepcovnet.test_sub").info("internal info msg")
            third.setLevel(logging.INFO)
            third.info("ignored thirdparty info")
            third.warning("thirdparty warn msg")
            try:
                raise KeyError("missing-key")
            except KeyError:
                logging.getLogger("stepcovnet.test_sub").exception("captured err")

            # StreamHandler pointing at our tee suppresses duplicate capture.
            extra_sh = logging.StreamHandler(sys.stderr)
            extra_sh.setLevel(logging.WARNING)
            logging.getLogger().addHandler(extra_sh)
            third.warning("single-stream-handler warn")
            logging.getLogger().removeHandler(extra_sh)
            extra_sh = None

            # Re-entrancy guard and handleError path on _DesktopLoggingHandler.
            handler = handle._log_handler
            rec = logging.LogRecord(
                "stepcovnet.reent", logging.INFO, __file__, 1, "skip", (), None
            )
            handler._local.busy = True
            handler.emit(rec)
            handler._local.busy = False
            with (
                mock.patch.object(
                    handler,
                    "format",
                    side_effect=RuntimeError("fmt-err"),
                    autospec=True,
                ),
                mock.patch.object(handler, "handleError", autospec=True) as m_err,
            ):
                handler.emit(rec)
                m_err.assert_called_once()

            # Overlapping capture handle keeps pkg_logger at INFO until the last closes.
            h_overlap = desktop_logs.install_console_capture(buf2)
            handles.append(h_overlap)
            handle.uninstall()
            self.assertEqual(pkg_logger.level, logging.INFO)
            h_overlap.uninstall()
            self.assertEqual(pkg_logger.level, logging.NOTSET)

            # Second install when pkg_logger already has an explicit level leaves it untouched.
            pkg_logger.setLevel(logging.DEBUG)
            h_preset = desktop_logs.install_console_capture(buf2)
            handles.append(h_preset)
            self.assertEqual(pkg_logger.level, logging.DEBUG)
            h_preset.uninstall()
            self.assertEqual(pkg_logger.level, logging.DEBUG)
        finally:
            if extra_sh is not None:
                logging.getLogger().removeHandler(extra_sh)
            for h in handles:
                h.uninstall()
            sys.stdout = orig_out
            sys.stderr = orig_err
            pkg_logger.setLevel(orig_pkg_level)
            third.setLevel(orig_third_level)

        entries2 = buf2.snapshot()["entries"]
        texts2 = [e["text"] for e in entries2]
        self.assertTrue(any("internal info msg" in t for t in texts2))
        self.assertFalse(any("ignored thirdparty info" in t for t in texts2))
        self.assertEqual(sum(1 for t in texts2 if "single-stream-handler warn" in t), 1)
        self.assertTrue(
            any(
                e["level"] == "warning" and "thirdparty warn msg" in e["text"]
                for e in entries2
            )
        )
        self.assertTrue(
            any(e["level"] == "error" and "captured err" in e["text"] for e in entries2)
        )

    def test_desktop_managers_emit_full_lifecycle_and_uv_logs(self) -> None:
        buf = desktop_logs.DesktopLogBuffer()
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            audio = root / "clip.wav"
            with wave.open(str(audio), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(8000)
                wf.writeframes(b"\x00\x00" * 1600)

            class _FakeOut:
                title = "Clip"
                bpm = 124
                offset = 0.0
                beat_grid = types.SimpleNamespace(
                    bpm=124.0, tracker="librosa", n_beats=42
                )

                def generate_sm_output(self, *, music_filename: str = "") -> str:
                    return (
                        f"#TITLE:Clip;\n#MUSIC:{music_filename};\n"
                        "#OFFSET:0.0;\n#BPMS:0.000=124.000;\n"
                        "#NOTES:\n dance-single:\n StepCOVNet:\n Hard:\n 8:\n"
                        " 0,0,0,0,0:\n1000\n0100\n0010\n0001\n;\n"
                    )

            gen_stub = mock.Mock(
                spec=[
                    "load_arrow_model_auto",
                    "generate_output_data",
                    "export_stepmania_song_folder",
                ]
            )
            gen_stub.load_arrow_model_auto.return_value = "arrow"
            gen_stub.generate_output_data.return_value = _FakeOut()
            bt_stub = mock.Mock(spec=["load_onset_model_auto"])
            bt_stub.load_onset_model_auto.return_value = "onset"
            pre_stub = mock.Mock(
                spec=["resolve_onset_model_path", "resolve_arrow_model_path"]
            )
            pre_stub.resolve_onset_model_path.return_value = "o.pt"
            pre_stub.resolve_arrow_model_path.return_value = "a.pt"

            jm = desktop_jobs.JobManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                lambda _c: None,
                preview_dir=root / "prev",
                pretrained_mod=pre_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
                logs=buf,
            )
            snap = jm.start_job(
                audio_path=str(audio),
                output_dir=str(root / "out"),
                settings={"preset": "default", "export_song_folder": False},
            )
            q = jm.subscribe(snap["job_id"])
            assert q is not None
            while q.get(timeout=5.0) is not None:
                pass

            # Duplicate stage emission dedup + consecutive download files preserved + error traceback.
            def _dup_then_fail(**kw: object) -> dict[str, object]:
                cb = kw["on_stage"]
                cb("beats", 0.22, "Downloading a.pt (50%)", None)  # type: ignore[operator]
                cb("beats", 0.22, "Downloading a.pt (100%)", None)  # type: ignore[operator]
                cb("beats", 0.22, "Downloading b.pt (100%)", None)  # type: ignore[operator]
                cb("beats", 0.25, "Custom stage", None)  # type: ignore[operator]
                cb("beats", 0.26, "Custom stage", None)  # type: ignore[operator]
                raise ValueError("beat_this got 0 beats")

            with mock.patch.object(
                jobs_exec,
                "execute_single_generation",
                side_effect=_dup_then_fail,
                autospec=True,
            ):
                snap2 = jm.start_job(
                    audio_path=str(audio),
                    output_dir=str(root / "out"),
                    settings={"preset": "default"},
                )
                q2 = jm.subscribe(snap2["job_id"])
                assert q2 is not None
                while q2.get(timeout=5.0) is not None:
                    pass

            # QueueManager logs batch start, deduplicated stages, and completion.
            qm = desktop_jobs.QueueManager(
                desktop_models.ModelSessionCache(),
                lambda p: f"/api/media/{pathlib.Path(p).name}",
                lambda _c: None,
                pretrained_mod=pre_stub,
                beat_tracking_mod=bt_stub,
                generator_mod=gen_stub,
                logs=buf,
            )
            qm.add_paths([str(audio)], output_dir=str(root / "batch_out"))
            qq = qm.subscribe()
            real_exec = jobs_exec.execute_single_generation

            def _exec_with_dup_stage(**kw: object) -> dict[str, object]:
                cb = kw["on_stage"]
                cb("beats", 0.25, "Batch dup", None)  # type: ignore[operator]
                cb("beats", 0.26, "Batch dup", None)  # type: ignore[operator]
                return real_exec(**kw)  # type: ignore[arg-type]

            with mock.patch.object(
                jobs_exec,
                "execute_single_generation",
                side_effect=_exec_with_dup_stage,
                autospec=True,
            ):
                qm.start(
                    settings={"preset": "default", "export_song_folder": False},
                    output_dir=str(root / "batch_out"),
                )
                while True:
                    q_snap = qq.get(timeout=5.0)
                    if (
                        q_snap["status"] == "idle"
                        and q_snap["items"]
                        and q_snap["items"][0]["status"] == "done"
                    ):
                        break
            qm.unsubscribe(qq)

            # TorchBackendManager logs uv stdout & stderr into DesktopLogBuffer.
            (root / "app").mkdir()
            (root / "app" / "requirements-desktop.txt").write_text(
                "torch\n", encoding="utf-8"
            )
            (root / ".venv").mkdir()
            mgr = desktop_accel.TorchBackendManager(app_root=root, logs=buf)
            with mock.patch.object(
                desktop_accel.subprocess_utils,
                "run_hidden",
                side_effect=[
                    subprocess.CompletedProcess(
                        args=["uv"],
                        returncode=0,
                        stdout="uv stdout line\n",
                        stderr="uv stderr line\n",
                    ),
                    subprocess.CompletedProcess(
                        args=["uv"], returncode=0, stdout="", stderr=""
                    ),
                ],
                autospec=True,
            ):
                mgr._run_uv_step(["uv", "pip", "install"], cwd=root)
                mgr._run_uv_step(["uv", "pip", "check"], cwd=root)

        texts = [e["text"] for e in buf.snapshot()["entries"]]
        start_idx = next(i for i, t in enumerate(texts) if "Started generation" in t)
        done_idx = next(i for i, t in enumerate(texts) if "Generation complete" in t)
        self.assertLess(start_idx, done_idx)
        self.assertTrue(
            any("Beat grid: 124.00 BPM (42 beats, tracker=librosa)" in t for t in texts)
        )
        self.assertTrue(any("Downloading a.pt" in t for t in texts))
        self.assertEqual(sum(1 for t in texts if "Downloading a.pt" in t), 1)
        self.assertTrue(any("Downloading b.pt" in t for t in texts))
        self.assertTrue(any("Batch queue started:" in t for t in texts))
        self.assertEqual(sum(1 for t in texts if "Batch dup" in t), 1)
        self.assertTrue(any("[batch:" in t and "[export]" in t for t in texts))
        self.assertTrue(
            any(
                "Generation failed" in t and "beat_this got 0 beats" in t for t in texts
            )
        )
        self.assertTrue(any("Traceback (most recent call last):" in t for t in texts))
        self.assertEqual(sum(1 for t in texts if "[beats] Custom stage" in t), 1)
        self.assertTrue(any("uv stdout line" in t for t in texts))
        self.assertTrue(any("uv stderr line" in t for t in texts))


if __name__ == "__main__":
    unittest.main()
