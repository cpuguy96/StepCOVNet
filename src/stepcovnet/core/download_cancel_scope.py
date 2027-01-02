"""Per-thread download scope, cancellable response wrappers, and hook helpers."""

from __future__ import annotations

import collections.abc
import contextlib
import dataclasses
import importlib
import inspect
import socket
import threading
import time
import typing

from stepcovnet.core import download_cancel_socket

_PROGRESS_THROTTLE_SEC: float = 0.12

ScopeGetter = collections.abc.Callable[[], "DownloadScope | None"]
ExtractSocketFn = collections.abc.Callable[[object], socket.socket | None]


@dataclasses.dataclass
class DownloadScope:
    """Per-thread cancellation and progress state for third-party downloads.

    Attributes:
        cancel_event: Event signalling cooperative cancellation.
        tracker: Active socket tracker for this thread scope.
        on_progress: Optional callback receiving ``(label, done, total)``.
        last_emit_ts: Monotonic timestamp of the previous progress emission.
        last_label: Last emitted download label.
        last_pct: Last emitted integer percentage (``-1`` when unknown).
    """

    cancel_event: threading.Event
    tracker: download_cancel_socket.CancelSocketTracker
    on_progress: collections.abc.Callable[[str, int, int | None], None] | None
    last_emit_ts: float = 0.0
    last_label: str = ""
    last_pct: int = -1
    _lock: threading.Lock = dataclasses.field(
        default_factory=threading.Lock, repr=False
    )

    def check_cancelled(self) -> None:
        """Raise :class:`DownloadCancelledError` when cancelled.

        Raises:
            DownloadCancelledError: If ``cancel_event`` is set.
        """
        if self.cancel_event.is_set():
            raise download_cancel_socket.DownloadCancelledError("Download cancelled.")

    def report_progress(
        self,
        label: str,
        done: int,
        total: int | None,
    ) -> None:
        """Emit throttled download progress updates to ``on_progress``.

        Args:
            label: Human-readable model/asset label.
            done: Completed byte count.
            total: Expected total bytes, or ``None`` if unknown.
        """
        if self.on_progress is None or self.cancel_event.is_set():
            return
        should_emit = False
        with self._lock:
            now = time.monotonic()
            pct = (
                int(round(100.0 * min(done, total) / total))
                if total is not None and total > 0
                else -1
            )
            finished = total is not None and total > 0 and done >= total
            if (
                label != self.last_label
                or finished
                or (
                    pct >= 0
                    and pct != self.last_pct
                    and now - self.last_emit_ts >= _PROGRESS_THROTTLE_SEC
                )
                or now - self.last_emit_ts >= _PROGRESS_THROTTLE_SEC * 2.0
            ):
                self.last_emit_ts = now
                self.last_label = label
                self.last_pct = pct
                should_emit = True
        if should_emit and not self.cancel_event.is_set():
            self.on_progress(label, done, total)


class CancellableUrllibResponse:
    """Proxy wrapping a ``urllib`` response to abort reads and stream progress."""

    def __init__(
        self,
        resp: typing.Any,
        scope: DownloadScope,
        *,
        url: str,
        extract_socket_fn: ExtractSocketFn | None = None,
    ) -> None:
        self._resp = resp
        self._scope = scope
        headers = getattr(resp, "headers", None)
        disp = headers.get("Content-Disposition") if headers is not None else None
        resp_url = getattr(resp, "url", "") or url
        self._offset, self._total = (
            download_cancel_socket.parse_content_range_offset_and_total(headers)
        )
        self._label = download_cancel_socket.infer_download_label(
            [url, resp_url], content_disposition=disp
        )
        self._report = download_cancel_socket.is_model_download(
            [url, resp_url], content_disposition=disp, total_bytes=self._total
        )
        self._done = self._offset
        resolver = (
            extract_socket_fn
            if extract_socket_fn is not None
            else download_cancel_socket.extract_socket
        )
        scope.tracker.register_socket(resolver(resp))

    def _read_one_chunk(self, size: int) -> bytes:
        """Read one bounded chunk while enforcing cooperative cancellation.

        Args:
            size: Maximum bytes to read in one underlying ``read`` call.

        Returns:
            Read byte slice (empty at EOF).

        Raises:
            DownloadCancelledError: If cancellation fired before or during read.
        """
        self._scope.check_cancelled()
        try:
            chunk: bytes = self._resp.read(size)
        except Exception as exc:
            if self._scope.cancel_event.is_set():
                raise download_cancel_socket.DownloadCancelledError(
                    "Download cancelled."
                ) from exc
            raise
        self._scope.check_cancelled()
        if chunk:
            self._done += len(chunk)
            if self._report:
                self._scope.report_progress(self._label, self._done, self._total)
        return chunk

    def read(self, amt: int | None = None) -> bytes:
        """Read up to ``amt`` bytes while checking ``cancel_event``.

        Args:
            amt: Byte count to read, or ``None``/negative to read until EOF.

        Returns:
            Concatenated bytes read from the wrapped response.

        Raises:
            DownloadCancelledError: If cancellation fired before or during read.
        """
        chunk_bytes = download_cancel_socket.CANCEL_CHUNK_BYTES
        if amt is None or amt < 0:
            parts: list[bytes] = []
            while True:
                chunk = self._read_one_chunk(chunk_bytes)
                if not chunk:
                    break
                parts.append(chunk)
            return b"".join(parts)
        remaining = int(amt)
        if remaining == 0:
            self._scope.check_cancelled()
            return b""
        if remaining <= chunk_bytes:
            return self._read_one_chunk(remaining)
        parts = []
        while remaining > 0:
            chunk = self._read_one_chunk(min(remaining, chunk_bytes))
            if not chunk:
                break
            parts.append(chunk)
            remaining -= len(chunk)
        return b"".join(parts)

    def readline(self, limit: int = -1) -> bytes:
        """Read one line while enforcing cooperative cancellation.

        Args:
            limit: Maximum number of bytes to read, or ``-1`` for unlimited.

        Returns:
            Single line bytes read from the wrapped response.

        Raises:
            DownloadCancelledError: If cancellation fired before or during read.
        """
        self._scope.check_cancelled()
        try:
            line: bytes = self._resp.readline(limit)
        except Exception as exc:
            if self._scope.cancel_event.is_set():
                raise download_cancel_socket.DownloadCancelledError(
                    "Download cancelled."
                ) from exc
            raise
        self._scope.check_cancelled()
        if line:
            self._done += len(line)
            if self._report:
                self._scope.report_progress(self._label, self._done, self._total)
        return line

    def __iter__(self) -> collections.abc.Iterator[bytes]:
        while True:
            line = self.readline()
            if not line:
                break
            yield line

    def close(self) -> None:
        """Close the wrapped response."""
        self._resp.close()

    def __enter__(self) -> CancellableUrllibResponse:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __getattr__(self, name: str) -> typing.Any:
        return getattr(self._resp, name)


def accepts_kwarg(fn: typing.Any, kwarg_name: str) -> bool:
    """Return ``True`` if ``fn`` accepts ``kwarg_name`` as a keyword argument.

    Args:
        fn: Callable object to inspect.
        kwarg_name: Keyword parameter name to look for.

    Returns:
        ``True`` if ``kwarg_name`` or ``**kwargs`` is present in ``fn``'s signature.
    """
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return kwarg_name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _optional_module(name: str) -> typing.Any | None:
    """Import an optional module by name, returning ``None`` if unavailable.

    Args:
        name: Dotted module import path.

    Returns:
        Imported module object, or ``None`` if import raises.
    """
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def preload_hook_modules() -> dict[str, typing.Any]:
    """Import optional download backends outside ``_HOOK_LOCK``.

    Returns:
        Mapping of dotted module names to imported modules for available backends.
    """
    names = (
        "torch.hub",
        "httpx",
        "httpcore._backends.sync",
        "huggingface_hub.file_download",
        "huggingface_hub.utils",
        "huggingface_hub.utils._xet",
        "requests",
        "urllib3.util.connection",
        "urllib3.connection",
    )
    loaded: dict[str, typing.Any] = {}
    for name in names:
        mod = _optional_module(name)
        if mod is not None:
            loaded[name] = mod
    return loaded


def make_cancellable_send(
    orig_send: collections.abc.Callable[..., typing.Any],
    *,
    get_scope: ScopeGetter,
) -> collections.abc.Callable[..., typing.Any]:
    """Wrap an HTTP client ``send`` method to honor active thread cancellation.

    Args:
        orig_send: Original client ``send`` method.
        get_scope: Zero-arg callable returning the calling thread's active scope.

    Returns:
        Wrapped ``send`` callable translating cancelled errors into
        :class:`DownloadCancelledError`.
    """

    def _wrapped_send(
        self: typing.Any, *args: typing.Any, **kwargs: typing.Any
    ) -> typing.Any:
        scope = get_scope()
        if scope is not None:
            scope.check_cancelled()
        try:
            return orig_send(self, *args, **kwargs)
        except Exception as exc:
            if scope is not None and scope.cancel_event.is_set():
                raise download_cancel_socket.DownloadCancelledError(
                    "Download cancelled."
                ) from exc
            raise

    return _wrapped_send


def make_cancellable_create_connection(
    orig_create: collections.abc.Callable[..., socket.socket],
    *,
    get_scope: ScopeGetter,
) -> collections.abc.Callable[..., socket.socket]:
    """Wrap ``create_connection`` so every TCP socket registers before TLS/headers.

    Args:
        orig_create: Original ``create_connection`` callable.
        get_scope: Zero-arg callable returning the calling thread's active scope.

    Returns:
        Wrapped ``create_connection`` callable registering created sockets.
    """

    def _wrapped_create(*args: typing.Any, **kwargs: typing.Any) -> socket.socket:
        scope = get_scope()
        if scope is None:
            return orig_create(*args, **kwargs)
        scope.check_cancelled()
        try:
            sock = orig_create(*args, **kwargs)
        except Exception as exc:
            if scope.cancel_event.is_set():
                raise download_cancel_socket.DownloadCancelledError(
                    "Download cancelled."
                ) from exc
            raise
        try:
            scope.tracker.register_socket(sock)
        except download_cancel_socket.DownloadCancelledError:
            with contextlib.suppress(OSError):
                sock.close()
            raise
        return sock

    return _wrapped_create


def iter_cancellable_response_chunks(
    resp: typing.Any,
    scope: DownloadScope,
    *,
    stream_attr: str,
    chunk_iter: collections.abc.Iterator[typing.Any],
    extract_socket_fn: ExtractSocketFn | None = None,
) -> collections.abc.Iterator[typing.Any]:
    """Yield response chunks while tracking socket abort and model progress.

    Args:
        resp: HTTP response object exposing ``url``, ``history``, ``headers``,
            and ``stream_attr``.
        scope: Active :class:`DownloadScope`.
        stream_attr: Attribute name holding the underlying stream (e.g. ``"raw"``).
        chunk_iter: Iterator yielding response byte chunks.
        extract_socket_fn: Optional socket extractor override.

    Yields:
        Chunks from ``chunk_iter`` while checking cancellation.

    Raises:
        DownloadCancelledError: If cancellation fires before or during iteration.
    """
    scope.check_cancelled()
    resolver = (
        extract_socket_fn
        if extract_socket_fn is not None
        else download_cancel_socket.extract_socket
    )
    scope.tracker.register_socket(resolver(getattr(resp, stream_attr, None)))
    urls = [str(getattr(r, "url", "")) for r in getattr(resp, "history", ())]
    urls.append(str(getattr(resp, "url", "")))
    headers = getattr(resp, "headers", None)
    disp = headers.get("Content-Disposition") if headers is not None else None
    offset, total = download_cancel_socket.parse_content_range_offset_and_total(headers)
    label = download_cancel_socket.infer_download_label(urls, content_disposition=disp)
    report = download_cancel_socket.is_model_download(
        urls, content_disposition=disp, total_bytes=total
    )
    done = offset
    try:
        for chunk in chunk_iter:
            scope.check_cancelled()
            if chunk:
                done += len(chunk)
                if report:
                    scope.report_progress(label, done, total)
            yield chunk
    except download_cancel_socket.DownloadCancelledError:
        raise
    except Exception as exc:
        if scope.cancel_event.is_set():
            raise download_cancel_socket.DownloadCancelledError(
                "Download cancelled."
            ) from exc
        raise
    scope.check_cancelled()


__all__ = [
    "CancellableUrllibResponse",
    "DownloadScope",
    "ExtractSocketFn",
    "ScopeGetter",
    "accepts_kwarg",
    "iter_cancellable_response_chunks",
    "make_cancellable_create_connection",
    "make_cancellable_send",
    "preload_hook_modules",
]
