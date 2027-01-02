"""Background preset/default model downloader and mirror verification."""

from __future__ import annotations

import collections.abc
import contextlib
import pathlib
import queue
import threading
import typing
import uuid

from stepcovnet.core import pretrained
from stepcovnet.desktop import launch as desktop_launch
from stepcovnet.desktop import logs as desktop_logs
from stepcovnet.desktop import models_storage
from stepcovnet.desktop import updates as desktop_updates
from stepcovnet.generator import presets


def preset_mirror_downloadable(
    preset_name: str,
    *,
    mirror_url: str,
    app_root: pathlib.Path,
    desktop_launch_mod: typing.Any = desktop_launch,
) -> bool:
    """Return ``True`` when every checkpoint in ``preset_name`` can be fetched safely.

    Remote HTTP(S) mirrors require every checkpoint entry in the preset manifest
    to have a pinned SHA-256 digest so downloads never fail verification mid-flight.

    Args:
        preset_name: Generation preset name (e.g. ``"fast"`` or ``"champion"``).
        mirror_url: Validated mirror base URL.
        app_root: Portable root directory for resolving target paths.
        desktop_launch_mod: Injectable ``desktop_launch`` module.

    Returns:
        ``True`` if all preset checkpoints are downloadable and verified.
    """
    try:
        items = desktop_launch_mod.collect_preset_download_items(
            preset_name, base_url=mirror_url, app_root=app_root
        )
    except (FileNotFoundError, ValueError, OSError):
        return False
    if not items:
        return False
    is_remote = mirror_url.strip().lower().startswith(("http://", "https://"))
    return all(bool(item.sha256) for item in items) if is_remote else True


class ModelDownloadManager:
    """Background preset/default model downloader with SSE subscriber streams."""

    def __init__(
        self,
        *,
        app_root: str | pathlib.Path | None = None,
        custom_paths_getter: (
            collections.abc.Callable[[], collections.abc.Iterable[str]] | None
        ) = None,
        logs: desktop_logs.DesktopLogBuffer | None = None,
    ) -> None:
        self._app_root = app_root
        self._custom_paths_getter = custom_paths_getter
        self._logs = logs
        self._lock = threading.Lock()
        self._downloads: dict[str, dict[str, typing.Any]] = {}
        self._subscribers: dict[
            str, list[queue.Queue[dict[str, typing.Any] | None]]
        ] = {}

    def start(
        self,
        preset_name: str,
        *,
        on_finish: collections.abc.Callable[[], None] | None = None,
    ) -> dict[str, typing.Any]:
        """Launch a background download for ``preset_name``.

        Args:
            preset_name: Preset key (``"fast"``, ``"champion"``, or ``"default"``).
            on_finish: Optional callback invoked once the background worker exits.

        Returns:
            Initial download snapshot containing ``download_id`` and ``status``.
        """
        dl_id = uuid.uuid4().hex[:12]
        snapshot: dict[str, typing.Any] = {
            "download_id": dl_id,
            "preset": preset_name,
            "status": "running",
            "progress": 0.0,
            "current_file": "",
            "bytes_done": 0,
            "total_bytes": 0,
            "message": f"Starting {preset_name} download",
            "error": None,
        }
        with self._lock:
            self._downloads[dl_id] = snapshot
            self._subscribers[dl_id] = []
            initial_snapshot = dict(snapshot)
        thread = threading.Thread(
            target=self._run_download,
            args=(dl_id, preset_name, on_finish),
            daemon=True,
        )
        desktop_logs.log_event(
            self._logs, f"Model download [{dl_id}] started: preset={preset_name}"
        )
        try:
            thread.start()
        except Exception:
            with self._lock:
                self._downloads[dl_id]["status"] = "error"
                self._downloads[dl_id]["error"] = "Failed to start download thread"
                self._subscribers.pop(dl_id, None)
            raise
        return initial_snapshot

    def is_running(self) -> bool:
        """Return ``True`` while any model download is currently running."""
        with self._lock:
            return any(
                snap.get("status") == "running" for snap in self._downloads.values()
            )

    def get(self, download_id: str) -> dict[str, typing.Any] | None:
        """Return latest snapshot for ``download_id`` or ``None``."""
        with self._lock:
            snap = self._downloads.get(download_id)
            return dict(snap) if snap is not None else None

    def subscribe(
        self, download_id: str
    ) -> queue.Queue[dict[str, typing.Any] | None] | None:
        """Subscribe to progress events for ``download_id``.

        Args:
            download_id: Target download identifier.

        Returns:
            Queue receiving event snapshots followed by ``None`` at completion,
            or ``None`` if ``download_id`` is unknown.
        """
        q: queue.Queue[dict[str, typing.Any] | None] = queue.Queue()
        with self._lock:
            snap = self._downloads.get(download_id)
            if snap is None:
                return None
            q.put(dict(snap))
            if snap["status"] != "running":
                q.put(None)
            else:
                self._subscribers.setdefault(download_id, []).append(q)
        return q

    def unsubscribe(
        self,
        download_id: str,
        q: queue.Queue[dict[str, typing.Any] | None],
    ) -> None:
        """Remove a subscriber queue from ``download_id``."""
        with self._lock:
            subs = self._subscribers.get(download_id)
            if subs and q in subs:
                subs.remove(q)

    def _emit(
        self,
        dl_id: str,
        *,
        finish: bool = False,
        **updates: typing.Any,
    ) -> None:
        """Update snapshot state and fan out to active subscribers."""
        with self._lock:
            snap = self._downloads[dl_id]
            snap.update(updates)
            payload = dict(snap)
            subs = list(self._subscribers.get(dl_id, []))
            if finish:
                self._subscribers.pop(dl_id, None)
        for q in subs:
            q.put(payload)
            if finish:
                q.put(None)

    def _run_download(
        self,
        dl_id: str,
        preset_name: str,
        on_finish: collections.abc.Callable[[], None] | None = None,
    ) -> None:
        """Execute mirror download or built-in default download inside worker."""
        root = models_storage.resolve_app_root(self._app_root)
        finish_called = False

        def _invoke_finish_once() -> None:
            nonlocal finish_called
            if not finish_called and on_finish is not None:
                finish_called = True
                try:
                    on_finish()
                except Exception as exc:  # noqa: BLE001
                    desktop_logs.log_exception(
                        self._logs,
                        f"Model download [{dl_id}] finish callback failed "
                        f"({preset_name})",
                        exc,
                    )

        try:
            if preset_name == presets.CUSTOM_PRESET_NAME:
                raise ValueError(
                    "Custom checkpoints cannot be downloaded; pick local .pt files."
                )
            mirror_url = desktop_launch.resolve_weights_base_url(app_root=root)
            if preset_name == "default":
                self._emit(
                    dl_id,
                    progress=0.1,
                    current_file="onset",
                    message="Downloading default onset model",
                )
                pretrained.resolve_onset_model_path(None)
                self._emit(
                    dl_id,
                    progress=0.55,
                    current_file="arrow",
                    message="Downloading default arrow model",
                )
                pretrained.resolve_arrow_model_path(None)
                _invoke_finish_once()
                desktop_logs.log_event(
                    self._logs,
                    f"Model download [{dl_id}] complete: default models ready",
                )
                self._emit(
                    dl_id,
                    finish=True,
                    status="done",
                    progress=1.0,
                    current_file="",
                    message="Default models ready",
                )
                return
            if not mirror_url:
                raise ValueError(
                    f"No download mirror configured for preset {preset_name!r}; "
                    "use Import Folder or choose Default."
                )

            with contextlib.suppress(Exception):
                desktop_launch.refresh_remote_presets(
                    root, base_url=mirror_url, force=True
                )

            try:
                expected_items = desktop_launch.collect_preset_download_items(
                    preset_name, base_url=mirror_url, app_root=root
                )
                file_order = [item.rel_path for item in expected_items]
            except (FileNotFoundError, ValueError, OSError):
                file_order = []
            seen_order: list[str] = []
            logged_files: set[str] = set()

            def _progress(rel_path: str, done: int, total: int | None) -> None:
                if file_order:
                    total_files = len(file_order)
                    file_idx = (
                        file_order.index(rel_path) if rel_path in file_order else 0
                    )
                else:
                    if rel_path not in seen_order:
                        seen_order.append(rel_path)
                    total_files = max(1, len(seen_order))
                    file_idx = seen_order.index(rel_path)
                file_frac = (
                    max(0.0, min(1.0, float(done) / float(total)))
                    if total is not None and total > 0
                    else 0.0
                )
                overall = (float(file_idx) + file_frac) / float(total_files)
                short_name = pathlib.PurePosixPath(rel_path).name
                if rel_path not in logged_files:
                    logged_files.add(rel_path)
                    size_note = (
                        f" ({float(total) / (1024 * 1024):.1f} MB)"
                        if total is not None and total > 0
                        else ""
                    )
                    desktop_logs.log_event(
                        self._logs,
                        f"Model download [{dl_id}] {file_idx + 1}/{total_files}: "
                        f"{short_name}{size_note}",
                    )
                self._emit(
                    dl_id,
                    progress=min(0.99, round(overall, 4)),
                    current_file=rel_path,
                    bytes_done=int(done),
                    total_bytes=int(total or 0),
                    message=f"Downloading {file_idx + 1}/{total_files}: {short_name}",
                )

            desktop_launch.ensure_preset_weights(
                preset_name,
                app_root=root,
                base_url=mirror_url,
                progress_cb=_progress,
            )
            with contextlib.suppress(Exception):
                custom_paths = (
                    tuple(self._custom_paths_getter())
                    if self._custom_paths_getter is not None
                    else ()
                )
                desktop_updates.prune_superseded_release_checkpoints(
                    root,
                    custom_paths=custom_paths,
                    only_if_portable=True,
                )
            _invoke_finish_once()
            desktop_logs.log_event(
                self._logs,
                f"Model download [{dl_id}] complete: {preset_name} models ready",
            )
            self._emit(
                dl_id,
                finish=True,
                status="done",
                progress=1.0,
                current_file="",
                message=f"{preset_name} models ready",
            )
        except Exception as exc:  # noqa: BLE001
            _invoke_finish_once()
            desktop_logs.log_exception(
                self._logs, f"Model download [{dl_id}] failed ({preset_name})", exc
            )
            self._emit(
                dl_id,
                finish=True,
                status="error",
                error=str(exc),
                message="Download failed",
            )
        finally:
            _invoke_finish_once()


__all__ = [
    "ModelDownloadManager",
    "preset_mirror_downloadable",
]
