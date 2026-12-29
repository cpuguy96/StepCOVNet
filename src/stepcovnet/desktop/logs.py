"""Thread-safe console log capture and SSE ring buffer for Desktop Studio."""

from __future__ import annotations

import collections
import collections.abc
import contextlib
import io
import logging
import queue
import re
import sys
import threading
import time
import traceback
import typing

MAX_LOG_ENTRIES = 2000
_SUBSCRIBER_QUEUE_MAX = 512
_MAX_PENDING_CHARS = 16384
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?=]*[A-Za-z]")
_ERROR_RE = re.compile(
    r"(?:traceback \(most recent call last\)|^error[:\s]|\berror:|exception:|critical:|failed:|(?-i:\b[A-Za-z_][A-Za-z0-9_]*Error:))",
    re.IGNORECASE,
)
_TRACEBACK_RE = re.compile(r"traceback \(most recent call last\)", re.IGNORECASE)
_WARNING_RE = re.compile(
    r"(?:userwarning|futurewarning|deprecationwarning|runtimewarning|\bwarning[:\s]|\bwarn[:\s])",
    re.IGNORECASE,
)


def strip_ansi(text: str) -> str:
    """Remove ANSI terminal color/cursor escape sequences from ``text``."""
    return _ANSI_ESCAPE_RE.sub("", text)


def infer_log_level(text: str, *, stream: str = "stdout") -> str:
    """Classify a console line as ``"error"``, ``"warning"``, or ``"info"``."""
    if _TRACEBACK_RE.search(text):
        return "error"
    if _WARNING_RE.search(text):
        return "warning"
    if _ERROR_RE.search(text):
        return "error"
    if stream == "stderr" and text.lstrip().startswith(("File ", "  ")):
        return "error"
    return "info"


class DesktopLogBuffer:
    """Bounded in-memory console log ring buffer with live SSE subscribers.

    Captures stdout, stderr, and explicit Desktop Studio lifecycle messages
    with automatic session-token redaction so users can safely inspect or copy
    diagnostic output even when launched without a terminal window.
    """

    def __init__(
        self,
        *,
        max_entries: int = MAX_LOG_ENTRIES,
        token_getter: collections.abc.Callable[[], str] | None = None,
    ) -> None:
        self._max_entries = max(16, int(max_entries))
        self._token_getter = token_getter
        self._lock = threading.Lock()
        self._entries: collections.deque[dict[str, typing.Any]] = collections.deque(
            maxlen=self._max_entries
        )
        self._next_seq = 1
        self._subscribers: list[queue.Queue[tuple[str, dict[str, typing.Any]]]] = []

    def _redact(self, text: str) -> str:
        """Scrub the active localhost session token from ``text`` if present."""
        if self._token_getter is None:
            return text
        token = str(self._token_getter() or "")
        if token and token in text:
            return text.replace(token, "[redacted]")
        return text

    def _broadcast_locked(
        self, event_name: str, payload: dict[str, typing.Any]
    ) -> None:
        """Enqueue an event for every active SSE subscriber without blocking."""
        for sub in list(self._subscribers):
            if sub.full():
                with contextlib.suppress(queue.Empty):
                    sub.get_nowait()
            with contextlib.suppress(queue.Full):
                sub.put_nowait((event_name, payload))

    def append(
        self,
        text: str,
        *,
        stream: str = "stdout",
        level: str | None = None,
        replace_progress: bool = False,
    ) -> list[dict[str, typing.Any]]:
        """Record one or more lines of text and notify live subscribers.

        Args:
            text: Raw console output chunk.
            stream: Source identifier (``"stdout"``, ``"stderr"``, or ``"system"``).
            level: Optional explicit level (``"info"``, ``"warning"``, ``"error"``).
            replace_progress: When ``True`` (carriage-return overwrite such as
                a progress bar), replace the latest entry if it was also a
                progress update from the same stream.

        Returns:
            List of newly recorded entry dictionaries.
        """
        cleaned = self._redact(strip_ansi(str(text)))
        raw_lines = [line.rstrip() for line in cleaned.splitlines()]
        lines = [line for line in raw_lines if line.strip()]
        if not lines:
            return []

        recorded: list[dict[str, typing.Any]] = []
        now = time.time()
        with self._lock:
            for line in lines:
                resolved_level = (
                    level
                    if level in {"info", "warning", "error"}
                    else infer_log_level(line, stream=stream)
                )
                effective_replace = bool(replace_progress) and resolved_level == "info"
                entry = {
                    "seq": self._next_seq,
                    "ts": round(now, 3),
                    "stream": stream,
                    "level": resolved_level,
                    "text": line,
                    "progress": effective_replace,
                }
                self._next_seq += 1
                if (
                    effective_replace
                    and self._entries
                    and self._entries[-1].get("progress")
                    and self._entries[-1].get("stream") == stream
                ):
                    self._entries[-1] = entry
                else:
                    self._entries.append(entry)
                recorded.append(entry)
                self._broadcast_locked("log", entry)
        return recorded

    def snapshot(self, *, after_seq: int = 0) -> dict[str, typing.Any]:
        """Return buffered entries with ``seq > after_seq``."""
        with self._lock:
            entries = [
                dict(item)
                for item in self._entries
                if int(item["seq"]) > int(after_seq)
            ]
            last_seq = (
                int(self._entries[-1]["seq"])
                if self._entries
                else max(0, self._next_seq - 1)
            )
            total = len(self._entries)
        return {
            "entries": entries,
            "last_seq": last_seq,
            "total": total,
        }

    def clear(self) -> None:
        """Clear all buffered log entries and notify live subscribers."""
        with self._lock:
            self._entries.clear()
            payload = {"last_seq": max(0, self._next_seq - 1), "total": 0}
            self._broadcast_locked("cleared", payload)

    def subscribe(
        self,
    ) -> tuple[
        queue.Queue[tuple[str, dict[str, typing.Any]]],
        dict[str, typing.Any],
    ]:
        """Register an SSE subscriber and atomically return its initial snapshot."""
        sub: queue.Queue[tuple[str, dict[str, typing.Any]]] = queue.Queue(
            maxsize=_SUBSCRIBER_QUEUE_MAX
        )
        with self._lock:
            entries = [dict(item) for item in self._entries]
            last_seq = (
                int(self._entries[-1]["seq"])
                if self._entries
                else max(0, self._next_seq - 1)
            )
            snap = {
                "entries": entries,
                "last_seq": last_seq,
                "total": len(entries),
            }
            self._subscribers.append(sub)
        return sub, snap

    def unsubscribe(self, sub: queue.Queue[tuple[str, dict[str, typing.Any]]]) -> None:
        """Unregister a previously subscribed SSE queue."""
        with self._lock, contextlib.suppress(ValueError):
            self._subscribers.remove(sub)


class _TeeStream(io.TextIOBase):
    """Non-blocking stream wrapper forwarding to ``wrapped`` and ``buffer``."""

    def __init__(
        self,
        wrapped: typing.TextIO | None,
        buffer: DesktopLogBuffer,
        *,
        stream_name: str,
    ) -> None:
        self._wrapped = wrapped
        self._buffer = buffer
        self._stream_name = stream_name
        self._pending = ""
        self._pending_is_progress = False
        self._write_lock = threading.Lock()
        self._local = threading.local()

    @property
    def encoding(self) -> str:  # type: ignore[override]
        return str(getattr(self._wrapped, "encoding", None) or "utf-8")

    @property
    def errors(self) -> str:  # type: ignore[override]
        return str(getattr(self._wrapped, "errors", None) or "replace")

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        if self._wrapped is not None and hasattr(self._wrapped, "isatty"):
            with contextlib.suppress(Exception):
                return bool(self._wrapped.isatty())
        return False

    def fileno(self) -> int:
        if self._wrapped is not None and hasattr(self._wrapped, "fileno"):
            return int(self._wrapped.fileno())
        raise io.UnsupportedOperation("fileno")

    def write(self, s: str) -> int:
        text = str(s)
        if not text:
            return 0
        if self._wrapped is not None:
            with contextlib.suppress(OSError, ValueError):
                self._wrapped.write(text)
        if getattr(self._local, "busy", False):
            return len(text)
        self._local.busy = True
        try:
            with self._write_lock:
                self._ingest_locked(text)
        finally:
            self._local.busy = False
        return len(text)

    def _emit_segment_locked(self, segment: str, *, as_progress: bool) -> None:
        """Append ``segment`` if non-empty; buffer keeps warnings/errors non-progress."""
        if not segment.strip():
            return
        self._buffer.append(
            segment, stream=self._stream_name, replace_progress=as_progress
        )

    def _ingest_locked(self, text: str) -> None:
        """Split ``text`` on newlines/carriage returns and emit complete lines."""
        normalized = text.replace("\r\n", "\n")
        buf = self._pending + normalized
        while buf:
            nl_idx = buf.find("\n")
            cr_idx = buf.find("\r")
            if nl_idx == -1 and cr_idx == -1:
                break
            if nl_idx != -1 and (cr_idx == -1 or nl_idx < cr_idx):
                segment = buf[:nl_idx]
                buf = buf[nl_idx + 1 :]
                is_progress = self._pending_is_progress
                self._pending_is_progress = False
                self._emit_segment_locked(segment, as_progress=is_progress)
            else:
                segment = buf[:cr_idx]
                buf = buf[cr_idx + 1 :]
                self._emit_segment_locked(segment, as_progress=True)
                self._pending_is_progress = True
        if len(buf) > _MAX_PENDING_CHARS:
            self._emit_segment_locked(buf, as_progress=self._pending_is_progress)
            self._pending_is_progress = False
            buf = ""
        self._pending = buf

    def flush(self) -> None:
        if self._wrapped is not None:
            with contextlib.suppress(OSError, ValueError):
                self._wrapped.flush()
        if getattr(self._local, "busy", False):
            return
        self._local.busy = True
        try:
            with self._write_lock:
                if self._pending.strip():
                    self._emit_segment_locked(
                        self._pending, as_progress=self._pending_is_progress
                    )
                    self._pending = ""
                    self._pending_is_progress = False
        finally:
            self._local.busy = False


class _DesktopLoggingHandler(logging.Handler):
    """Forward ``stepcovnet.*`` INFO+ and third-party WARNING+ logs to buffer."""

    def __init__(
        self,
        buffer: DesktopLogBuffer,
        *,
        tee_streams: tuple[_TeeStream, ...],
    ) -> None:
        super().__init__(level=logging.INFO)
        self._buffer = buffer
        self._tee_streams = tee_streams
        self._local = threading.local()
        self.setFormatter(logging.Formatter("[%(name)s] %(message)s"))

    def _handled_by_tee_stream_handler(self, record: logging.LogRecord) -> bool:
        """Return ``True`` if another StreamHandler already writes to our tee."""
        cur: logging.Logger | None = logging.getLogger(record.name)
        while cur is not None:
            for h in cur.handlers:
                if (
                    h is not self
                    and isinstance(h, logging.StreamHandler)
                    and getattr(h, "stream", None) in self._tee_streams
                    and record.levelno >= h.level
                ):
                    return True
            cur = cur.parent
        return False

    def emit(self, record: logging.LogRecord) -> None:
        is_stepcovnet = record.name == "stepcovnet" or record.name.startswith(
            "stepcovnet."
        )
        if record.levelno < logging.WARNING and not is_stepcovnet:
            return
        if self._handled_by_tee_stream_handler(record):
            return
        if getattr(self._local, "busy", False):
            return
        self._local.busy = True
        try:
            rendered = self.format(record)
            if record.levelno >= logging.ERROR:
                level, stream = "error", "stderr"
            elif record.levelno >= logging.WARNING:
                level, stream = "warning", "stderr"
            else:
                level, stream = "info", "stdout"
            self._buffer.append(rendered, stream=stream, level=level)
        except Exception:  # noqa: BLE001
            self.handleError(record)
        finally:
            self._local.busy = False


def log_event(
    buffer: DesktopLogBuffer | None,
    message: str,
    *,
    level: str = "info",
    stream: str = "system",
) -> None:
    """Safely append a structured Desktop Studio event line if ``buffer`` is set."""
    if buffer is None:
        return
    buffer.append(message, stream=stream, level=level)


def log_exception(
    buffer: DesktopLogBuffer | None,
    summary: str,
    exc: BaseException,
) -> None:
    """Record an error summary and full formatted traceback into ``buffer``."""
    if buffer is None:
        return
    buffer.append(
        f"{summary}: {type(exc).__name__}: {exc}",
        stream="system",
        level="error",
    )
    if exc.__traceback__ is not None:
        tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        buffer.append(tb_text, stream="stderr", level="error")


_pkg_log_lock = threading.Lock()
_pkg_log_refcount = 0
_pkg_log_saved_level = logging.NOTSET


class ConsoleCaptureHandle:
    """Handle for cleanly restoring ``sys.stdout``, ``sys.stderr``, and logging."""

    def __init__(
        self,
        *,
        orig_stdout: typing.TextIO | None,
        orig_stderr: typing.TextIO | None,
        tee_stdout: _TeeStream,
        tee_stderr: _TeeStream,
        log_handler: _DesktopLoggingHandler,
        owns_pkg_level: bool = False,
    ) -> None:
        self._orig_stdout = orig_stdout
        self._orig_stderr = orig_stderr
        self._tee_stdout = tee_stdout
        self._tee_stderr = tee_stderr
        self._log_handler = log_handler
        self._owns_pkg_level = owns_pkg_level
        self._closed = False

    def uninstall(self) -> None:
        """Flush pending text and restore original stdio streams and logging."""
        global _pkg_log_refcount
        with _pkg_log_lock:
            if self._closed:
                return
            self._closed = True
            if self._owns_pkg_level:
                _pkg_log_refcount = max(0, _pkg_log_refcount - 1)
                if (
                    _pkg_log_refcount == 0
                    and logging.getLogger("stepcovnet").level == logging.INFO
                ):
                    logging.getLogger("stepcovnet").setLevel(_pkg_log_saved_level)
        logging.getLogger().removeHandler(self._log_handler)
        with contextlib.suppress(Exception):
            self._tee_stdout.flush()
        with contextlib.suppress(Exception):
            self._tee_stderr.flush()
        if sys.stdout is self._tee_stdout:
            sys.stdout = self._orig_stdout  # type: ignore[assignment]
        if sys.stderr is self._tee_stderr:
            sys.stderr = self._orig_stderr  # type: ignore[assignment]


def install_console_capture(buffer: DesktopLogBuffer) -> ConsoleCaptureHandle:
    """Tee ``sys.stdout``, ``sys.stderr``, and Python logging into ``buffer``."""
    global _pkg_log_refcount, _pkg_log_saved_level
    orig_out = sys.stdout
    orig_err = sys.stderr
    tee_out = _TeeStream(orig_out, buffer, stream_name="stdout")
    tee_err = _TeeStream(orig_err, buffer, stream_name="stderr")
    sys.stdout = tee_out  # type: ignore[assignment]
    sys.stderr = tee_err  # type: ignore[assignment]
    log_handler = _DesktopLoggingHandler(buffer, tee_streams=(tee_out, tee_err))
    logging.getLogger().addHandler(log_handler)
    pkg_logger = logging.getLogger("stepcovnet")
    owns_pkg_level = False
    with _pkg_log_lock:
        if _pkg_log_refcount > 0:
            _pkg_log_refcount += 1
            owns_pkg_level = True
        elif pkg_logger.level == logging.NOTSET:
            _pkg_log_saved_level = pkg_logger.level
            pkg_logger.setLevel(logging.INFO)
            _pkg_log_refcount = 1
            owns_pkg_level = True
    return ConsoleCaptureHandle(
        orig_stdout=orig_out,
        orig_stderr=orig_err,
        tee_stdout=tee_out,
        tee_stderr=tee_err,
        log_handler=log_handler,
        owns_pkg_level=owns_pkg_level,
    )


__all__ = [
    "ConsoleCaptureHandle",
    "DesktopLogBuffer",
    "MAX_LOG_ENTRIES",
    "infer_log_level",
    "install_console_capture",
    "log_event",
    "log_exception",
    "strip_ansi",
]
