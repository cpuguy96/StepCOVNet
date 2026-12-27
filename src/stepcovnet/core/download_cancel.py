"""Thread-scoped download cancellation and progress hooks for Desktop Studio."""

from __future__ import annotations

import collections.abc
import contextlib
import dataclasses
import importlib
import inspect
import pathlib
import socket
import ssl
import sys
import threading
import time
import typing
import urllib.parse
import urllib.request
import weakref
from http import client as http_client

_CANCEL_CHUNK_BYTES: int = 16 * 1024
_WATCHER_POLL_SEC: float = 0.02
_PROGRESS_THROTTLE_SEC: float = 0.12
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
_UNSET: typing.Final[object] = object()


class DownloadCancelledError(RuntimeError):
    """Raised when an active model or asset download is aborted by cancellation."""


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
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
        """Reject ``https`` downgrades and non-HTTP(S) redirect schemes."""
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
    """Recursively inspect wrapper attributes for a live socket instance."""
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
    """Extract a filename from an HTTP ``Content-Disposition`` header linearly."""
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


def _is_model_download(
    urls: collections.abc.Sequence[str],
    *,
    content_disposition: str | None = None,
    total_bytes: int | None = None,
) -> bool:
    """Return ``True`` when a transfer represents model weights worth surfacing."""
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


def _parse_content_range_offset_and_total(
    headers: typing.Any,
) -> tuple[int, int | None]:
    """Extract ``(start_offset, total_bytes)`` from HTTP ``Content-Range`` or length."""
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
        """Drop dead/closed weakrefs and return currently live sockets."""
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
            except BaseException as exc:  # noqa: BLE001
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
            except BaseException as exc:  # noqa: BLE001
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


@dataclasses.dataclass
class _DownloadScope:
    """Per-thread cancellation and progress state for third-party downloads."""

    cancel_event: threading.Event
    tracker: CancelSocketTracker
    on_progress: collections.abc.Callable[[str, int, int | None], None] | None
    last_emit_ts: float = 0.0
    last_label: str = ""
    last_pct: int = -1
    _lock: threading.Lock = dataclasses.field(
        default_factory=threading.Lock, repr=False
    )

    def check_cancelled(self) -> None:
        """Raise :class:`DownloadCancelledError` when cancelled."""
        if self.cancel_event.is_set():
            raise DownloadCancelledError("Download cancelled.")

    def report_progress(
        self,
        label: str,
        done: int,
        total: int | None,
    ) -> None:
        """Emit throttled download progress updates to ``on_progress``."""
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


class _CancellableUrllibResponse:
    """Proxy wrapping a ``urllib`` response to abort reads and stream progress."""

    def __init__(
        self,
        resp: typing.Any,
        scope: _DownloadScope,
        *,
        url: str,
    ) -> None:
        self._resp = resp
        self._scope = scope
        headers = getattr(resp, "headers", None)
        disp = headers.get("Content-Disposition") if headers is not None else None
        resp_url = getattr(resp, "url", "") or url
        self._offset, self._total = _parse_content_range_offset_and_total(headers)
        self._label = infer_download_label([url, resp_url], content_disposition=disp)
        self._report = _is_model_download(
            [url, resp_url], content_disposition=disp, total_bytes=self._total
        )
        self._done = self._offset
        scope.tracker.register_socket(extract_socket(resp))

    def _read_one_chunk(self, size: int) -> bytes:
        """Read one bounded chunk while enforcing cooperative cancellation."""
        self._scope.check_cancelled()
        try:
            chunk: bytes = self._resp.read(size)
        except Exception as exc:  # noqa: BLE001
            if self._scope.cancel_event.is_set():
                raise DownloadCancelledError("Download cancelled.") from exc
            raise
        self._scope.check_cancelled()
        if chunk:
            self._done += len(chunk)
            if self._report:
                self._scope.report_progress(self._label, self._done, self._total)
        return chunk

    def read(self, amt: int | None = None) -> bytes:
        """Read up to ``amt`` bytes while checking ``cancel_event``."""
        if amt is None or amt < 0:
            parts: list[bytes] = []
            while True:
                chunk = self._read_one_chunk(_CANCEL_CHUNK_BYTES)
                if not chunk:
                    break
                parts.append(chunk)
            return b"".join(parts)
        remaining = int(amt)
        if remaining == 0:
            self._scope.check_cancelled()
            return b""
        if remaining <= _CANCEL_CHUNK_BYTES:
            return self._read_one_chunk(remaining)
        parts = []
        while remaining > 0:
            chunk = self._read_one_chunk(min(remaining, _CANCEL_CHUNK_BYTES))
            if not chunk:
                break
            parts.append(chunk)
            remaining -= len(chunk)
        return b"".join(parts)

    def readline(self, limit: int = -1) -> bytes:
        """Read one line while enforcing cooperative cancellation."""
        self._scope.check_cancelled()
        try:
            line: bytes = self._resp.readline(limit)
        except Exception as exc:  # noqa: BLE001
            if self._scope.cancel_event.is_set():
                raise DownloadCancelledError("Download cancelled.") from exc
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

    def __enter__(self) -> _CancellableUrllibResponse:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __getattr__(self, name: str) -> typing.Any:
        return getattr(self._resp, name)


_HOOK_LOCK = threading.Lock()
_HOOK_REFCOUNT = 0
_SCOPES: dict[int, _DownloadScope] = {}
_INSTALLED: list[tuple[typing.Any, str, typing.Any, typing.Any]] = []
_REAL_URLOPEN = urllib.request.urlopen


def _accepts_kwarg(fn: typing.Any, kwarg_name: str) -> bool:
    """Return ``True`` if ``fn`` accepts ``kwarg_name`` as a keyword argument."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return kwarg_name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _optional_module(name: str) -> typing.Any | None:
    """Import an optional module by name, returning ``None`` if unavailable."""
    try:
        return importlib.import_module(name)
    except Exception:  # noqa: BLE001
        return None


def _preload_hook_modules() -> dict[str, typing.Any]:
    """Import optional download backends outside ``_HOOK_LOCK`` to avoid import deadlocks."""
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


def _current_scope() -> _DownloadScope | None:
    """Return the active :class:`_DownloadScope` for the calling thread, if any."""
    return _SCOPES.get(threading.get_ident())


def _patch_attr_locked(target: typing.Any, attr: str, wrapper: typing.Any) -> None:
    """Record original attribute and install ``wrapper`` while holding ``_HOOK_LOCK``."""
    orig = getattr(target, attr)
    _INSTALLED.append((target, attr, orig, wrapper))
    setattr(target, attr, wrapper)


def _make_cancellable_send(
    orig_send: collections.abc.Callable[..., typing.Any],
) -> collections.abc.Callable[..., typing.Any]:
    """Wrap an HTTP client ``send`` method to honor active thread cancellation."""

    def _wrapped_send(
        self: typing.Any, *args: typing.Any, **kwargs: typing.Any
    ) -> typing.Any:
        scope = _current_scope()
        if scope is not None:
            scope.check_cancelled()
        try:
            return orig_send(self, *args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            if scope is not None and scope.cancel_event.is_set():
                raise DownloadCancelledError("Download cancelled.") from exc
            raise

    return _wrapped_send


def _make_cancellable_create_connection(
    orig_create: collections.abc.Callable[..., socket.socket],
) -> collections.abc.Callable[..., socket.socket]:
    """Wrap ``create_connection`` so every TCP socket registers before TLS/headers."""

    def _wrapped_create(*args: typing.Any, **kwargs: typing.Any) -> socket.socket:
        scope = _current_scope()
        if scope is None:
            return orig_create(*args, **kwargs)
        scope.check_cancelled()
        try:
            sock = orig_create(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            if scope.cancel_event.is_set():
                raise DownloadCancelledError("Download cancelled.") from exc
            raise
        try:
            scope.tracker.register_socket(sock)
        except DownloadCancelledError:
            with contextlib.suppress(OSError):
                sock.close()
            raise
        return sock

    return _wrapped_create


def _iter_cancellable_response_chunks(
    resp: typing.Any,
    scope: _DownloadScope,
    *,
    stream_attr: str,
    chunk_iter: collections.abc.Iterator[typing.Any],
) -> collections.abc.Iterator[typing.Any]:
    """Yield response chunks while tracking socket abort and model progress."""
    scope.check_cancelled()
    scope.tracker.register_socket(extract_socket(getattr(resp, stream_attr, None)))
    urls = [str(getattr(r, "url", "")) for r in getattr(resp, "history", ())]
    urls.append(str(getattr(resp, "url", "")))
    headers = getattr(resp, "headers", None)
    disp = headers.get("Content-Disposition") if headers is not None else None
    offset, total = _parse_content_range_offset_and_total(headers)
    label = infer_download_label(urls, content_disposition=disp)
    report = _is_model_download(urls, content_disposition=disp, total_bytes=total)
    done = offset
    try:
        for chunk in chunk_iter:
            scope.check_cancelled()
            if chunk:
                done += len(chunk)
                if report:
                    scope.report_progress(label, done, total)
            yield chunk
    except DownloadCancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        if scope.cancel_event.is_set():
            raise DownloadCancelledError("Download cancelled.") from exc
        raise
    scope.check_cancelled()


def _install_hooks_locked(modules: dict[str, typing.Any]) -> None:
    """Install thread-filtered cancel/progress hooks while holding ``_HOOK_LOCK``."""
    orig_create_conn = socket.create_connection
    _patch_attr_locked(
        socket,
        "create_connection",
        _make_cancellable_create_connection(orig_create_conn),
    )

    orig_wrap_socket = ssl.SSLContext.wrap_socket

    def _wrapped_ssl_wrap_socket(
        self: ssl.SSLContext,
        sock: socket.socket,
        server_side: bool = False,
        do_handshake_on_connect: bool = True,
        suppress_ragged_eofs: bool = True,
        server_hostname: str | bytes | None = None,
        session: typing.Any = None,
    ) -> ssl.SSLSocket:
        scope = _current_scope()
        if scope is None or server_side:
            return orig_wrap_socket(
                self,
                sock,
                server_side=server_side,
                do_handshake_on_connect=do_handshake_on_connect,
                suppress_ragged_eofs=suppress_ragged_eofs,
                server_hostname=server_hostname,
                session=session,
            )
        scope.check_cancelled()
        ssl_sock = orig_wrap_socket(
            self,
            sock,
            server_side=False,
            do_handshake_on_connect=False,
            suppress_ragged_eofs=suppress_ragged_eofs,
            server_hostname=server_hostname,
            session=session,
        )
        try:
            scope.tracker.register_socket(ssl_sock)
            if do_handshake_on_connect:
                ssl_sock.do_handshake()
                scope.check_cancelled()
        except BaseException as exc:  # noqa: BLE001
            with contextlib.suppress(OSError):
                ssl_sock.close()
            if (
                not isinstance(exc, DownloadCancelledError)
                and isinstance(exc, Exception)
                and scope.cancel_event.is_set()
            ):
                raise DownloadCancelledError("Download cancelled.") from exc
            raise
        return ssl_sock

    _patch_attr_locked(ssl.SSLContext, "wrap_socket", _wrapped_ssl_wrap_socket)

    orig_urlopen = urllib.request.urlopen

    def _make_urlopen_wrapper(
        base_urlopen: collections.abc.Callable[..., typing.Any],
    ) -> collections.abc.Callable[..., typing.Any]:
        def _wrapped_urlopen(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
            scope = _current_scope()
            if scope is None:
                return base_urlopen(*args, **kwargs)
            scope.check_cancelled()
            url = args[0] if args else kwargs.get("url")
            data = args[1] if len(args) > 1 else kwargs.get("data")
            timeout = args[2] if len(args) > 2 else kwargs.get("timeout", _UNSET)
            extra_args = args[3:]
            url_str = getattr(url, "full_url", str(url))
            allowed_kw = {"url", "data", "timeout", "context"}
            use_cancellable_opener = (
                base_urlopen is _REAL_URLOPEN
                and isinstance(url, (str, urllib.request.Request))
                and not extra_args
                and set(kwargs) <= allowed_kw
            )
            try:
                if use_cancellable_opener and isinstance(
                    url, (str, urllib.request.Request)
                ):
                    opener = build_cancellable_opener(
                        _SafeRedirectHandler(),
                        cancel_event=scope.cancel_event,
                        tracker=scope.tracker,
                        context=kwargs.get("context"),
                    )
                    resp = (
                        opener.open(url, data=data)
                        if timeout is _UNSET
                        else opener.open(url, data=data, timeout=timeout)
                    )
                else:
                    resp = base_urlopen(*args, **kwargs)
            except DownloadCancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                if scope.cancel_event.is_set():
                    raise DownloadCancelledError("Download cancelled.") from exc
                raise
            if scope.cancel_event.is_set():
                with contextlib.suppress(Exception):
                    resp.close()
                raise DownloadCancelledError("Download cancelled.")
            try:
                return _CancellableUrllibResponse(resp, scope, url=url_str)
            except BaseException:
                with contextlib.suppress(Exception):
                    resp.close()
                raise

        return _wrapped_urlopen

    _patch_attr_locked(urllib.request, "urlopen", _make_urlopen_wrapper(orig_urlopen))

    torch_hub = modules.get("torch.hub")
    if torch_hub is not None and hasattr(torch_hub, "urlopen"):
        _patch_attr_locked(
            torch_hub, "urlopen", _make_urlopen_wrapper(torch_hub.urlopen)
        )

    httpcore_sync = modules.get("httpcore._backends.sync")
    if httpcore_sync is not None and hasattr(httpcore_sync, "SyncStream"):
        sync_stream_cls = httpcore_sync.SyncStream
        orig_sync_read = sync_stream_cls.read
        orig_sync_tls = sync_stream_cls.start_tls

        def _wrapped_sync_read(
            self: typing.Any, max_bytes: int, timeout: float | None = None
        ) -> bytes:
            scope = _current_scope()
            if scope is not None:
                scope.tracker.register_socket(getattr(self, "_sock", None))
            return orig_sync_read(self, max_bytes, timeout=timeout)

        def _wrapped_sync_tls(
            self: typing.Any, *args: typing.Any, **kwargs: typing.Any
        ) -> typing.Any:
            scope = _current_scope()
            if scope is not None:
                scope.tracker.register_socket(getattr(self, "_sock", None))
            stream = orig_sync_tls(self, *args, **kwargs)
            if scope is not None:
                scope.tracker.register_socket(getattr(stream, "_sock", None))
            return stream

        _patch_attr_locked(sync_stream_cls, "read", _wrapped_sync_read)
        _patch_attr_locked(sync_stream_cls, "start_tls", _wrapped_sync_tls)

    httpx_mod = modules.get("httpx")
    if httpx_mod is not None:
        orig_send = httpx_mod.Client.send
        orig_iter_bytes = httpx_mod.Response.iter_bytes

        def _wrapped_httpx_iter_bytes(
            self: typing.Any, chunk_size: int | None = None
        ) -> collections.abc.Iterator[bytes]:
            scope = _current_scope()
            if scope is None:
                yield from orig_iter_bytes(self, chunk_size=chunk_size)
                return
            eff_chunk: int | None = (
                int(chunk_size)
                if chunk_size is not None and 0 < chunk_size < _CANCEL_CHUNK_BYTES
                else None
            )
            yield from _iter_cancellable_response_chunks(
                self,
                scope,
                stream_attr="stream",
                chunk_iter=orig_iter_bytes(self, chunk_size=eff_chunk),
            )

        _patch_attr_locked(httpx_mod.Client, "send", _make_cancellable_send(orig_send))
        _patch_attr_locked(httpx_mod.Response, "iter_bytes", _wrapped_httpx_iter_bytes)

    hf_fd = modules.get("huggingface_hub.file_download")
    hf_utils = modules.get("huggingface_hub.utils")
    hf_xet_mod = modules.get("huggingface_hub.utils._xet")
    if hf_xet_mod is not None and hasattr(hf_xet_mod, "get_xet_session"):
        orig_get_xet_session = hf_xet_mod.get_xet_session

        def _wrapped_get_xet_session() -> typing.Any:
            scope = _current_scope()
            if scope is not None:
                scope.check_cancelled()
            session = orig_get_xet_session()
            if scope is not None and scope.cancel_event.is_set():
                abort_hf_xet_if_active()
                raise DownloadCancelledError("Download cancelled.")
            return session

        _patch_attr_locked(hf_xet_mod, "get_xet_session", _wrapped_get_xet_session)

    if hf_fd is not None and hasattr(hf_fd, "xet_get"):
        orig_xet_get = hf_fd.xet_get
        supports_tqdm_class = _accepts_kwarg(orig_xet_get, "tqdm_class")

        def _wrapped_xet_get(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
            scope = _current_scope()
            if scope is None:
                return orig_xet_get(*args, **kwargs)
            scope.check_cancelled()
            # Pre-create the Xet session before registering abort callback to close
            # the lazy-init race window if cancel fires before download starts.
            if hf_xet_mod is not None and hasattr(hf_xet_mod, "get_xet_session"):
                with contextlib.suppress(Exception):
                    hf_xet_mod.get_xet_session()
            scope.tracker.register_abort_callback(abort_hf_xet_if_active)
            scope.check_cancelled()
            incomplete_path = kwargs.get("incomplete_path")
            displayed = str(kwargs.get("displayed_filename") or "")
            expected_size = kwargs.get("expected_size")
            label = infer_download_label(
                [str(incomplete_path or ""), displayed],
                fallback=displayed or "model",
            )
            base_tqdm = kwargs.get("tqdm_class")
            if supports_tqdm_class and kwargs.get("_tqdm_bar") is None:
                parent_cls = (
                    base_tqdm
                    if base_tqdm is not None
                    else getattr(hf_utils, "tqdm", None)
                )
                if isinstance(parent_cls, type):

                    class _CancellableXetTqdm(parent_cls):  # type: ignore[valid-type, misc]
                        def __init__(
                            self, *t_args: typing.Any, **t_kwargs: typing.Any
                        ) -> None:
                            self._tracked_done = int(t_kwargs.get("initial") or 0)
                            super().__init__(*t_args, **t_kwargs)

                        def update(self, n: int | float = 1) -> typing.Any:
                            if scope.cancel_event.is_set():
                                abort_hf_xet_if_active()
                                raise DownloadCancelledError("Download cancelled.")
                            if n is not None:
                                self._tracked_done += int(n)
                            res = super().update(n)
                            raw_n = getattr(self, "n", 0)
                            done_val = max(
                                self._tracked_done,
                                int(raw_n) if isinstance(raw_n, (int, float)) else 0,
                            )
                            total_val = (
                                int(self.total)
                                if getattr(self, "total", None)
                                else (int(expected_size) if expected_size else None)
                            )
                            scope.report_progress(label, done_val, total_val)
                            return res

                    kwargs = dict(kwargs)
                    kwargs["tqdm_class"] = _CancellableXetTqdm
            try:
                return orig_xet_get(*args, **kwargs)
            except DownloadCancelledError:
                raise
            except KeyboardInterrupt:
                abort_hf_xet_if_active()
                raise
            except Exception as exc:  # noqa: BLE001
                if scope.cancel_event.is_set():
                    abort_hf_xet_if_active()
                    raise DownloadCancelledError("Download cancelled.") from exc
                raise

        _patch_attr_locked(hf_fd, "xet_get", _wrapped_xet_get)

    u3_conn_util = modules.get("urllib3.util.connection")
    if u3_conn_util is not None and hasattr(u3_conn_util, "create_connection"):
        _patch_attr_locked(
            u3_conn_util,
            "create_connection",
            _make_cancellable_create_connection(u3_conn_util.create_connection),
        )

    u3_conn = modules.get("urllib3.connection")
    if u3_conn is not None and hasattr(u3_conn, "HTTPConnection"):
        u3_http_cls = u3_conn.HTTPConnection
        orig_u3_getresp = u3_http_cls.getresponse

        def _wrapped_u3_getresp(
            self: typing.Any, *args: typing.Any, **kwargs: typing.Any
        ) -> typing.Any:
            scope = _current_scope()
            if scope is not None:
                scope.tracker.register_socket(getattr(self, "sock", None))
            return orig_u3_getresp(self, *args, **kwargs)

        _patch_attr_locked(u3_http_cls, "getresponse", _wrapped_u3_getresp)

    requests_mod = modules.get("requests")
    if requests_mod is not None:
        orig_req_send = requests_mod.Session.send
        orig_iter_content = requests_mod.Response.iter_content

        def _wrapped_iter_content(
            self: typing.Any,
            chunk_size: int | None = 1,
            decode_unicode: bool = False,
        ) -> collections.abc.Iterator[typing.Any]:
            scope = _current_scope()
            if scope is None:
                yield from orig_iter_content(
                    self, chunk_size=chunk_size, decode_unicode=decode_unicode
                )
                return
            eff_chunk = (
                min(int(chunk_size), _CANCEL_CHUNK_BYTES)
                if isinstance(chunk_size, int) and chunk_size > 0
                else _CANCEL_CHUNK_BYTES
            )
            yield from _iter_cancellable_response_chunks(
                self,
                scope,
                stream_attr="raw",
                chunk_iter=orig_iter_content(
                    self, chunk_size=eff_chunk, decode_unicode=decode_unicode
                ),
            )

        _patch_attr_locked(
            requests_mod.Session, "send", _make_cancellable_send(orig_req_send)
        )
        _patch_attr_locked(requests_mod.Response, "iter_content", _wrapped_iter_content)


def _uninstall_hooks_locked() -> None:
    """Restore every still-installed download wrapper cleanly in reverse order."""
    for target, attr, orig, installed in reversed(_INSTALLED):
        if getattr(target, attr, None) is installed:
            setattr(target, attr, orig)
    _INSTALLED.clear()


@contextlib.contextmanager
def cancellable_third_party_downloads(
    cancel_event: threading.Event,
    *,
    on_progress: collections.abc.Callable[[str, int, int | None], None] | None = None,
) -> collections.abc.Iterator[None]:
    """Make ``torch.hub``, Hugging Face, and ``gdown`` downloads cancellable on this thread.

    HTTP, ``urllib``, ``torch.hub``, ``httpx``, and ``requests`` hooks are
    reference-counted and filtered by ``threading.get_ident()`` so other threads
    are unaffected. Cancelling an active ``hf_xet`` transfer invokes Hugging Face's
    process-level ``abort_xet_session()`` helper.

    Args:
        cancel_event: Cooperative cancellation event for the active job.
        on_progress: Optional callback receiving ``(label, bytes_done, total_bytes)``.

    Yields:
        Control while cancellation hooks are active.
    """
    global _HOOK_REFCOUNT
    tid = threading.get_ident()
    modules = _preload_hook_modules()
    with CancelSocketTracker(cancel_event) as tracker:
        scope = _DownloadScope(
            cancel_event=cancel_event,
            tracker=tracker,
            on_progress=on_progress,
        )
        with _HOOK_LOCK:
            if _HOOK_REFCOUNT == 0:
                try:
                    _install_hooks_locked(modules)
                except BaseException:
                    _uninstall_hooks_locked()
                    raise
            prev_scope = _SCOPES.get(tid)
            _SCOPES[tid] = scope
            _HOOK_REFCOUNT += 1
        try:
            yield
        finally:
            with _HOOK_LOCK:
                if prev_scope is None:
                    _SCOPES.pop(tid, None)
                else:
                    _SCOPES[tid] = prev_scope
                _HOOK_REFCOUNT = max(0, _HOOK_REFCOUNT - 1)
                if _HOOK_REFCOUNT == 0:
                    _uninstall_hooks_locked()


__all__ = [
    "CancelSocketTracker",
    "DownloadCancelledError",
    "abort_hf_xet_if_active",
    "abort_socket",
    "build_cancellable_opener",
    "cancellable_third_party_downloads",
    "extract_socket",
    "infer_download_label",
]
