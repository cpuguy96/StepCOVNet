"""Socket tracking, redirect safety, label inference, and cancellable urllib opener."""

from __future__ import annotations

import collections.abc
import contextlib
import pathlib
import socket
import ssl
import sys
import threading
import typing
import urllib.parse
import urllib.request
import weakref
from http import client as http_client

CANCEL_CHUNK_BYTES: int = 16 * 1024
_WATCHER_POLL_SEC: float = 0.02
_MIN_PROGRESS_REPORT_BYTES: int = 512 * 1024
_ALLOWED_REDIRECT_SCHEMES: frozenset[str] = frozenset({"http", "https"})
_HTTPS_ONLY_SCHEMES: frozenset[str] = frozenset({"https"})
_MODEL_EXTS: frozenset[str] = frozenset(
    {".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".onnx", ".zip"}
)
_SOCKET_ATTRS: tuple[str, ...] = (
    "fp",
    "raw",
    "_sock",
    "stream",
    "_httpcore_stream",
    "_connection",
    "_network_stream",
    "socket",
    "_fp",
)


class DownloadCancelledError(RuntimeError):
    """Raised when an active model or asset download is aborted by cancellation."""


class SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler blocking scheme downgrades and non-HTTP(S) redirects."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: typing.Any,
        code: int,
        msg: str,
        headers: typing.Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        """Reject ``https`` downgrades and non-HTTP(S) redirect schemes.

        Args:
            req: Original HTTP request.
            fp: Open response body stream.
            code: HTTP redirect status code.
            msg: HTTP status reason string.
            headers: Response headers mapping.
            newurl: Target URL from the ``Location`` header.

        Returns:
            New :class:`urllib.request.Request`, or ``None`` if ignored.

        Raises:
            ValueError: If ``newurl`` uses a disallowed or downgraded scheme.
        """
        orig_scheme = urllib.parse.urlparse(req.full_url).scheme.lower()
        target_scheme = urllib.parse.urlparse(newurl).scheme.lower()
        allowed = (
            _HTTPS_ONLY_SCHEMES if orig_scheme == "https" else _ALLOWED_REDIRECT_SCHEMES
        )
        if target_scheme not in allowed:
            raise ValueError(
                f"Disallowed redirect scheme {target_scheme!r} from {orig_scheme!r}."
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def extract_socket(obj: object) -> socket.socket | None:
    """Walk wrapper objects safely to locate an underlying ``socket.socket``.

    Args:
        obj: HTTP response, stream, or transport wrapper object.

    Returns:
        Underlying ``socket.socket`` (including ``ssl.SSLSocket``) or ``None``.
    """
    return _extract_socket_impl(obj, depth=0, seen=set())


def _extract_socket_impl(
    obj: object,
    *,
    depth: int,
    seen: set[int],
) -> socket.socket | None:
    """Recursively inspect wrapper attributes for a live socket instance.

    Args:
        obj: Candidate wrapper object.
        depth: Current recursion depth (capped at 8).
        seen: Set of visited object IDs to guard against cycles.

    Returns:
        First discovered ``socket.socket`` instance, or ``None``.
    """
    if obj is None or depth > 8 or id(obj) in seen:
        return None
    seen.add(id(obj))
    if isinstance(obj, socket.socket):
        return obj
    for attr in _SOCKET_ATTRS:
        child = getattr(obj, attr, None)
        if child is not None:
            found = _extract_socket_impl(child, depth=depth + 1, seen=seen)
            if found is not None:
                return found
    raw_dict = getattr(obj, "__dict__", None)
    if isinstance(raw_dict, dict):
        for val in list(raw_dict.values()):
            if val is not None and not isinstance(
                val, (str, bytes, int, float, bool, tuple, list, dict, set)
            ):
                found = _extract_socket_impl(val, depth=depth + 1, seen=seen)
                if found is not None:
                    return found
    return None


def abort_socket(sock: socket.socket | None) -> None:
    """Shut down a socket safely across threads without mutating ``SSLSocket._sslobj``.

    Invokes the base C ``socket.socket.shutdown(sock, SHUT_RDWR)`` directly so
    concurrent ``ssl.SSLSocket.read()`` or ``do_handshake()`` calls are woken
    via the kernel without racing on CPython's ``_sslobj = None`` assignment or
    closing an fd owned by another thread.

    Args:
        sock: Socket instance to abort, or ``None``.
    """
    if sock is None:
        return
    with contextlib.suppress(OSError):
        if sock.fileno() == -1:
            return
        socket.socket.shutdown(sock, socket.SHUT_RDWR)


def abort_hf_xet_if_active() -> None:
    """Abort an active Hugging Face Xet session if ``hf_xet`` is currently loaded."""
    xet_mod = sys.modules.get("huggingface_hub.utils._xet")
    if xet_mod is None:
        return
    holder = getattr(xet_mod, "_GLOBAL_XET_HOLDER", None)
    if holder is None or getattr(holder, "_session", None) is None:
        return
    abort_fn = getattr(xet_mod, "abort_xet_session", None)
    if callable(abort_fn):
        with contextlib.suppress(Exception):
            abort_fn()


def _filename_from_content_disposition(header: str | None) -> str:
    """Extract a filename from an HTTP ``Content-Disposition`` header linearly.

    Args:
        header: Raw ``Content-Disposition`` header string, or ``None``.

    Returns:
        Sanitized basename extracted from ``filename``/``filename*``, or ``""``.
    """
    if not header:
        return ""
    for part in header.split(";"):
        stripped = part.strip()
        lower = stripped.lower()
        if lower.startswith("filename="):
            raw = stripped[len("filename=") :].strip().strip("\"'")
            if raw:
                return pathlib.PurePosixPath(raw.replace("\\", "/")).name
        if lower.startswith("filename*="):
            raw = stripped[len("filename*=") :].strip()
            idx = raw.find("''")
            decoded = urllib.parse.unquote(raw[idx + 2 :] if idx != -1 else raw)
            cleaned = decoded.strip().strip("\"'")
            if cleaned:
                return pathlib.PurePosixPath(cleaned.replace("\\", "/")).name
    return ""


def infer_download_label(
    urls: collections.abc.Sequence[str],
    *,
    content_disposition: str | None = None,
    fallback: str = "model",
) -> str:
    """Infer a concise human-readable model label from URLs or headers.

    Args:
        urls: Candidate request/redirect URLs or local cache paths.
        content_disposition: Optional ``Content-Disposition`` header value.
        fallback: Fallback label when no name can be derived.

    Returns:
        Friendly model label suitable for Desktop Studio progress status.
    """
    combined = " ".join(str(u) for u in urls if u).lower()
    if "beat_this" in combined or "final0.ckpt" in combined:
        return "Beat This!"
    if "hdemucs" in combined:
        return "HDemucs"
    if (
        "mert-v1" in combined
        or "m-a-p/mert" in combined
        or "models--m-a-p--mert" in combined
    ):
        return "MERT"
    if (
        "openmuq/muq" in combined
        or "muq-large" in combined
        or "models--openmuq--muq" in combined
    ):
        return "MuQ"
    if "omar-rq" in combined or "omar_rq" in combined:
        return "OMAR-RQ"
    disp_name = _filename_from_content_disposition(content_disposition)
    if disp_name:
        return disp_name
    for candidate in reversed(urls):
        parsed = urllib.parse.urlparse(str(candidate))
        name = pathlib.PurePosixPath(parsed.path.replace("\\", "/")).name
        if name:
            return urllib.parse.unquote(name)
    return fallback


def is_model_download(
    urls: collections.abc.Sequence[str],
    *,
    content_disposition: str | None = None,
    total_bytes: int | None = None,
) -> bool:
    """Return ``True`` when a transfer represents model weights worth surfacing.

    Args:
        urls: Candidate request/redirect URLs.
        content_disposition: Optional ``Content-Disposition`` header value.
        total_bytes: Optional expected content length in bytes.

    Returns:
        ``True`` if size or filename indicates a model weights transfer.
    """
    if total_bytes is not None and total_bytes >= _MIN_PROGRESS_REPORT_BYTES:
        return True
    disp_name = _filename_from_content_disposition(content_disposition).lower()
    if pathlib.PurePosixPath(disp_name).suffix in _MODEL_EXTS:
        return True
    for raw in urls:
        path = urllib.parse.urlparse(str(raw)).path.lower()
        if pathlib.PurePosixPath(path).suffix in _MODEL_EXTS:
            return True
    return False


def parse_content_range_offset_and_total(
    headers: typing.Any,
) -> tuple[int, int | None]:
    """Extract ``(start_offset, total_bytes)`` from HTTP ``Content-Range`` or length.

    Args:
        headers: HTTP response headers mapping, or ``None``.

    Returns:
        Tuple of ``(start_offset, total_bytes_or_none)``.
    """
    if headers is None:
        return (0, None)
    raw_range = headers.get("Content-Range")
    if isinstance(raw_range, str) and raw_range.lower().startswith("bytes "):
        spec = raw_range[6:].strip()
        range_part, sep, total_part = spec.partition("/")
        start_str, _, _end_str = range_part.partition("-")
        if sep and start_str.isascii() and start_str.isdigit():
            total_val = (
                int(total_part)
                if total_part.isascii() and total_part.isdigit()
                else None
            )
            return (int(start_str), total_val)
    raw_len = headers.get("Content-Length")
    text = str(raw_len).strip() if raw_len is not None else ""
    return (0, int(text) if text.isascii() and text.isdigit() else None)


class CancelSocketTracker:
    """Context manager watching ``cancel_event`` and aborting registered sockets.

    Attributes:
        cancel_event: Event signalling cooperative cancellation.
    """

    def __init__(self, cancel_event: threading.Event) -> None:
        self.cancel_event = cancel_event
        self._lock = threading.Lock()
        self._sockets: list[weakref.ref[socket.socket]] = []
        self._callbacks: list[collections.abc.Callable[[], None]] = []
        self._done = threading.Event()
        self._watcher: threading.Thread | None = None

    def _prune_live_sockets_locked(self) -> list[socket.socket]:
        """Drop dead/closed weakrefs and return currently live sockets.

        Returns:
            List of open sockets still referenced by this tracker.
        """
        live_refs: list[weakref.ref[socket.socket]] = []
        live_socks: list[socket.socket] = []
        for ref in self._sockets:
            sock = ref()
            if sock is None:
                continue
            try:
                if sock.fileno() == -1:
                    continue
            except OSError:
                continue
            live_refs.append(ref)
            live_socks.append(sock)
        self._sockets = live_refs
        return live_socks

    def register_socket(self, sock: socket.socket | None) -> None:
        """Track ``sock`` weakly for immediate shutdown if ``cancel_event`` fires.

        Args:
            sock: Active socket object, or ``None``.

        Raises:
            DownloadCancelledError: If ``cancel_event`` is already set.
        """
        if sock is None:
            if self.cancel_event.is_set():
                raise DownloadCancelledError("Download cancelled.")
            return
        with self._lock:
            already_cancelled = self.cancel_event.is_set()
            if not already_cancelled:
                live = self._prune_live_sockets_locked()
                if all(existing is not sock for existing in live):
                    self._sockets.append(weakref.ref(sock))
        if already_cancelled:
            abort_socket(sock)
            raise DownloadCancelledError("Download cancelled.")

    def register_abort_callback(
        self, callback: collections.abc.Callable[[], None]
    ) -> None:
        """Register a zero-arg abort callback invoked if ``cancel_event`` fires.

        Args:
            callback: Callable that interrupts an in-flight download backend.

        Raises:
            DownloadCancelledError: If ``cancel_event`` is already set.
        """
        with self._lock:
            already_cancelled = self.cancel_event.is_set()
            if not already_cancelled and callback not in self._callbacks:
                self._callbacks.append(callback)
        if already_cancelled:
            with contextlib.suppress(Exception):
                callback()
            raise DownloadCancelledError("Download cancelled.")

    def _abort_all(self) -> None:
        """Shut down every registered socket and run all abort callbacks."""
        with self._lock:
            socks = self._prune_live_sockets_locked()
            cbs = list(self._callbacks)
        for sock in socks:
            abort_socket(sock)
        for cb in cbs:
            with contextlib.suppress(Exception):
                cb()

    def _watch_loop(self) -> None:
        """Wait for ``cancel_event`` until cancelled or context exits."""
        while not self._done.is_set():
            if self.cancel_event.wait(timeout=_WATCHER_POLL_SEC):
                self._abort_all()
                return

    def __enter__(self) -> CancelSocketTracker:
        with self._lock:
            if self._watcher is not None:
                raise RuntimeError(
                    "CancelSocketTracker cannot be re-entered while active."
                )
            self._sockets.clear()
            self._callbacks.clear()
            self._done.clear()
            watcher = threading.Thread(target=self._watch_loop, daemon=True)
            self._watcher = watcher
        watcher.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._done.set()
        with self._lock:
            watcher = self._watcher
            self._watcher = None
        if watcher is not None:
            watcher.join(timeout=1.0)


def build_cancellable_opener(
    redirect_handler: urllib.request.BaseHandler,
    *,
    cancel_event: threading.Event,
    tracker: CancelSocketTracker,
    context: ssl.SSLContext | None = None,
) -> urllib.request.OpenerDirector:
    """Build a ``urllib`` opener whose HTTP(S) sockets abort immediately on cancel.

    Args:
        redirect_handler: Redirect handler validating redirect target schemes.
        cancel_event: Event signalling cancellation.
        tracker: Active :class:`CancelSocketTracker` for this download.
        context: Optional SSL context for HTTPS connections.

    Returns:
        Configured :class:`urllib.request.OpenerDirector`.
    """

    class _TrackedHTTPConnection(http_client.HTTPConnection):
        def connect(self) -> None:
            if cancel_event.is_set():
                raise DownloadCancelledError("Download cancelled.")
            super().connect()
            try:
                tracker.register_socket(self.sock)
            except BaseException:
                with contextlib.suppress(OSError):
                    self.close()
                raise

    class _TrackedHTTPSConnection(http_client.HTTPSConnection):
        def connect(self) -> None:
            if cancel_event.is_set():
                raise DownloadCancelledError("Download cancelled.")
            create_conn = getattr(self, "_create_connection", socket.create_connection)
            raw_sock = create_conn(
                (self.host, self.port),
                self.timeout,
                getattr(self, "source_address", None),
            )
            self.sock = raw_sock
            try:
                tunnel_host = getattr(self, "_tunnel_host", None)
                if tunnel_host:
                    tracker.register_socket(raw_sock)
                    self._tunnel()  # type: ignore[attr-defined]
                server_hostname = tunnel_host or self.host
                ssl_sock = self._context.wrap_socket(  # type: ignore[attr-defined]
                    raw_sock,
                    server_hostname=server_hostname,
                    do_handshake_on_connect=False,
                )
            except BaseException as exc:
                with contextlib.suppress(OSError):
                    raw_sock.close()
                self.sock = None
                if (
                    not isinstance(exc, DownloadCancelledError)
                    and isinstance(exc, Exception)
                    and cancel_event.is_set()
                ):
                    raise DownloadCancelledError("Download cancelled.") from exc
                raise
            self.sock = ssl_sock
            try:
                tracker.register_socket(ssl_sock)
                ssl_sock.do_handshake()
                if cancel_event.is_set():
                    raise DownloadCancelledError("Download cancelled.")
            except BaseException as exc:
                with contextlib.suppress(OSError):
                    ssl_sock.close()
                self.sock = None
                if isinstance(exc, DownloadCancelledError):
                    raise
                if isinstance(exc, Exception) and cancel_event.is_set():
                    raise DownloadCancelledError("Download cancelled.") from exc
                raise

    class _TrackedHTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req: urllib.request.Request) -> http_client.HTTPResponse:
            return self.do_open(_TrackedHTTPConnection, req)

    class _TrackedHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request) -> http_client.HTTPResponse:
            return self.do_open(
                _TrackedHTTPSConnection,
                req,
                context=getattr(self, "_context", None),
            )

    if context is None:
        eff_context = ssl.create_default_context()
        eff_context.minimum_version = ssl.TLSVersion.TLSv1_2
    else:
        eff_context = context
    https_handler = _TrackedHTTPSHandler(context=eff_context)
    return urllib.request.build_opener(
        _TrackedHTTPHandler(),
        https_handler,
        redirect_handler,
    )


__all__ = [
    "CANCEL_CHUNK_BYTES",
    "CancelSocketTracker",
    "DownloadCancelledError",
    "SafeRedirectHandler",
    "abort_hf_xet_if_active",
    "abort_socket",
    "build_cancellable_opener",
    "extract_socket",
    "infer_download_label",
    "is_model_download",
    "parse_content_range_offset_and_total",
]
