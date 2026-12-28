from __future__ import annotations

import io
import queue
import sys
import unittest

from stepcovnet.desktop import logs as desktop_logs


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


if __name__ == "__main__":
    unittest.main()
