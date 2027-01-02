"""Thread-scoped download cancellation and progress hooks for Desktop Studio."""

from __future__ import annotations

import collections.abc
import contextlib
import socket
import ssl
import threading
import typing
import urllib.request

from stepcovnet.core import download_cancel_scope, download_cancel_socket

_UNSET: typing.Final[object] = object()

DownloadCancelledError = download_cancel_socket.DownloadCancelledError
SafeRedirectHandler = download_cancel_socket.SafeRedirectHandler
CancelSocketTracker = download_cancel_socket.CancelSocketTracker
extract_socket = download_cancel_socket.extract_socket
abort_socket = download_cancel_socket.abort_socket
abort_hf_xet_if_active = download_cancel_socket.abort_hf_xet_if_active
infer_download_label = download_cancel_socket.infer_download_label
build_cancellable_opener = download_cancel_socket.build_cancellable_opener

_HOOK_LOCK = threading.Lock()
_HOOK_REFCOUNT = 0
_SCOPES: dict[int, download_cancel_scope.DownloadScope] = {}
_INSTALLED: list[tuple[typing.Any, str, typing.Any, typing.Any]] = []
_REAL_URLOPEN = urllib.request.urlopen


def _current_scope() -> download_cancel_scope.DownloadScope | None:
    """Return the active :class:`DownloadScope` for the calling thread, if any."""
    return _SCOPES.get(threading.get_ident())


def _patch_attr_locked(target: typing.Any, attr: str, wrapper: typing.Any) -> None:
    """Record original attribute and install ``wrapper`` while holding lock.

    Args:
        target: Module or class whose attribute is being patched.
        attr: Attribute name to replace on ``target``.
        wrapper: Replacement callable or object to install.
    """
    orig = getattr(target, attr)
    _INSTALLED.append((target, attr, orig, wrapper))
    setattr(target, attr, wrapper)


def _install_hooks_locked(modules: dict[str, typing.Any]) -> None:
    """Install thread-filtered cancel/progress hooks while holding lock.

    Args:
        modules: Preloaded mapping of optional backend module names to modules.
    """
    orig_create_conn = socket.create_connection
    _patch_attr_locked(
        socket,
        "create_connection",
        download_cancel_scope.make_cancellable_create_connection(
            orig_create_conn, get_scope=_current_scope
        ),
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
        except BaseException as exc:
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
                        SafeRedirectHandler(),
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
            except Exception as exc:
                if scope.cancel_event.is_set():
                    raise DownloadCancelledError("Download cancelled.") from exc
                raise
            if scope.cancel_event.is_set():
                with contextlib.suppress(Exception):
                    resp.close()
                raise DownloadCancelledError("Download cancelled.")
            try:
                return download_cancel_scope.CancellableUrllibResponse(
                    resp,
                    scope,
                    url=url_str,
                    extract_socket_fn=extract_socket,
                )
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
        chunk_bytes = download_cancel_socket.CANCEL_CHUNK_BYTES

        def _wrapped_httpx_iter_bytes(
            self: typing.Any, chunk_size: int | None = None
        ) -> collections.abc.Iterator[bytes]:
            scope = _current_scope()
            if scope is None:
                yield from orig_iter_bytes(self, chunk_size=chunk_size)
                return
            eff_chunk: int | None = (
                int(chunk_size)
                if chunk_size is not None and 0 < chunk_size < chunk_bytes
                else None
            )
            yield from download_cancel_scope.iter_cancellable_response_chunks(
                self,
                scope,
                stream_attr="stream",
                chunk_iter=orig_iter_bytes(self, chunk_size=eff_chunk),
                extract_socket_fn=extract_socket,
            )

        _patch_attr_locked(
            httpx_mod.Client,
            "send",
            download_cancel_scope.make_cancellable_send(
                orig_send, get_scope=_current_scope
            ),
        )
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
        supports_tqdm_class = download_cancel_scope.accepts_kwarg(
            orig_xet_get, "tqdm_class"
        )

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
            except Exception as exc:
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
            download_cancel_scope.make_cancellable_create_connection(
                u3_conn_util.create_connection, get_scope=_current_scope
            ),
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
        req_chunk_bytes = download_cancel_socket.CANCEL_CHUNK_BYTES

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
                min(int(chunk_size), req_chunk_bytes)
                if isinstance(chunk_size, int) and chunk_size > 0
                else req_chunk_bytes
            )
            yield from download_cancel_scope.iter_cancellable_response_chunks(
                self,
                scope,
                stream_attr="raw",
                chunk_iter=orig_iter_content(
                    self, chunk_size=eff_chunk, decode_unicode=decode_unicode
                ),
                extract_socket_fn=extract_socket,
            )

        _patch_attr_locked(
            requests_mod.Session,
            "send",
            download_cancel_scope.make_cancellable_send(
                orig_req_send, get_scope=_current_scope
            ),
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
    """Make ``torch.hub``, Hugging Face, and ``gdown`` downloads cancellable.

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
    modules = download_cancel_scope.preload_hook_modules()
    with CancelSocketTracker(cancel_event) as tracker:
        scope = download_cancel_scope.DownloadScope(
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
    "SafeRedirectHandler",
    "abort_hf_xet_if_active",
    "abort_socket",
    "build_cancellable_opener",
    "cancellable_third_party_downloads",
    "extract_socket",
    "infer_download_label",
]
