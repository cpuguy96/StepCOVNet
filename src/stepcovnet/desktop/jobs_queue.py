"""Sequential batch QueueManager reusing warm models and streaming SSE snapshots."""

from __future__ import annotations

import collections.abc
import pathlib
import queue
import threading
import typing
import uuid

from stepcovnet.core import audio_metadata, pretrained
from stepcovnet.desktop import accel as desktop_accel
from stepcovnet.desktop import jobs_exec, jobs_models
from stepcovnet.desktop import logs as desktop_logs
from stepcovnet.desktop import models as desktop_models


class QueueManager:
    """Sequential batch queue reusing warm models and streaming SSE snapshots."""

    def __init__(
        self,
        session_cache: desktop_models.ModelSessionCache,
        register_media: collections.abc.Callable[[str | pathlib.Path], str],
        on_chart_created: collections.abc.Callable[[dict[str, typing.Any]], None],
        *,
        app_root: pathlib.Path | None = None,
        preview_dir: pathlib.Path | None = None,
        generator_mod: typing.Any = None,
        beat_tracking_mod: typing.Any = None,
        pretrained_mod: typing.Any = pretrained,
        is_other_busy: collections.abc.Callable[[], bool] | None = None,
        exec_lock: threading.Lock | None = None,
        logs: desktop_logs.DesktopLogBuffer | None = None,
    ) -> None:
        self._session_cache = session_cache
        self._register_media = register_media
        self._on_chart_created = on_chart_created
        self._app_root = app_root
        self._preview_dir = preview_dir
        self._generator_mod = generator_mod
        self._beat_tracking_mod = beat_tracking_mod
        self._pretrained_mod = pretrained_mod
        self._is_other_busy = is_other_busy
        self._logs = logs
        self._lock = threading.Lock()
        self._exec_lock = exec_lock if exec_lock is not None else threading.Lock()
        self._status = "idle"
        self._pack_name = ""
        self._output_dir = ""
        self._items: list[dict[str, typing.Any]] = []
        self._item_attempts: dict[str, str] = {}
        self._pause_event = threading.Event()
        self._cancel_event = threading.Event()
        self._settings: dict[str, typing.Any] = {}
        self._worker: threading.Thread | None = None
        self._subscribers: list[queue.Queue[dict[str, typing.Any]]] = []

    def is_running(self) -> bool:
        """Return ``True`` while a non-cancelled batch queue worker is active."""
        with self._lock:
            return (
                self._worker is not None
                and self._worker.is_alive()
                and self._status != "cancelled"
                and not self._cancel_event.is_set()
            )

    def snapshot(self) -> dict[str, typing.Any]:
        """Return current queue snapshot dictionary."""
        with self._lock:
            return {
                "status": self._status,
                "pack_name": self._pack_name,
                "output_dir": self._output_dir,
                "items": [dict(item) for item in self._items],
            }

    def subscribe(self) -> queue.Queue[dict[str, typing.Any]]:
        """Register an SSE subscriber queue seeded with the current snapshot.

        Returns:
            Queue receiving snapshot updates.
        """
        q: queue.Queue[dict[str, typing.Any]] = queue.Queue()
        snap = self.snapshot()
        q.put(snap)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, typing.Any]]) -> None:
        """Unregister an SSE subscriber queue.

        Args:
            q: Subscriber queue previously returned by :meth:`subscribe`.
        """
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _broadcast(self) -> None:
        """Send current snapshot to all subscribers."""
        snap = self.snapshot()
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            q.put(snap)

    def add_paths(
        self,
        paths: collections.abc.Sequence[str],
        *,
        pack_name: str | None = None,
        output_dir: str | None = None,
    ) -> dict[str, typing.Any]:
        """Add audio files or folders (recursively expanded) to the batch queue.

        Args:
            paths: Audio file or directory paths to add.
            pack_name: Optional pack subfolder name override.
            output_dir: Optional output directory override.

        Returns:
            Updated queue snapshot dictionary.
        """
        discovered = jobs_models.discover_audio_files(paths)
        prepared = [
            (audio, audio_metadata.read_audio_metadata(audio)) for audio in discovered
        ]
        with self._lock:
            if pack_name is not None:
                self._pack_name = pack_name.strip()
            if output_dir is not None:
                self._output_dir = output_dir.strip()
            for audio, meta in prepared:
                self._items.append(
                    {
                        "id": uuid.uuid4().hex[:10],
                        "audio_path": str(audio),
                        "filename": audio.name,
                        "title": meta.title or audio.stem,
                        "status": "queued",
                        "progress": 0.0,
                        "stage": "",
                        "message": "Queued",
                        "error": None,
                        "chart_id": None,
                        "chart": None,
                    }
                )
        self._broadcast()
        return self.snapshot()

    def start(
        self,
        *,
        settings: dict[str, typing.Any],
        pack_name: str | None = None,
        output_dir: str | None = None,
    ) -> dict[str, typing.Any]:
        """Start or resume sequential batch execution.

        Args:
            settings: Merged generation settings dictionary.
            pack_name: Optional pack subfolder name override.
            output_dir: Optional destination folder override.

        Returns:
            Updated queue snapshot dictionary.

        Raises:
            ValueError: If another job is busy, offline prerequisites are unmet,
                online mode is selected, or ``output_dir`` is empty.
        """
        if self._is_other_busy is not None and self._is_other_busy():
            raise ValueError("A Studio generation job is currently running.")
        if (
            self._generator_mod is None
            and not desktop_accel.is_offline_engine_installed()
        ):
            raise ValueError(
                "Batch Queue runs locally offline. Install the Offline AI engine in Models first."
            )
        if str(settings.get("run_mode") or "").strip().lower() == "online":
            raise ValueError(
                "Batch Queue requires Offline mode. Switch to Offline mode to run batch packs."
            )
        with self._lock:
            next_pack = pack_name.strip() if pack_name is not None else self._pack_name
            next_out = (
                output_dir.strip() if output_dir is not None else self._output_dir
            )
            if not next_out:
                raise ValueError("Please choose an output folder.")
            if (
                self._worker is not None
                and self._worker.is_alive()
                and not self._cancel_event.is_set()
            ):
                self._status = "running"
            else:
                run_cancel_event = threading.Event()
                new_worker = threading.Thread(
                    target=self._run_loop,
                    args=(run_cancel_event,),
                    daemon=True,
                )
                prev_cancel = self._cancel_event
                prev_status = self._status
                prev_worker = self._worker
                self._cancel_event = run_cancel_event
                self._status = "running"
                self._worker = new_worker
                try:
                    new_worker.start()
                except BaseException:
                    self._cancel_event = prev_cancel
                    self._status = prev_status
                    self._worker = prev_worker
                    raise
            self._pack_name = next_pack
            self._output_dir = next_out
            self._pause_event.clear()
            self._settings = dict(settings)
            queued_count = sum(1 for item in self._items if item["status"] == "queued")
            out_snapshot = self._output_dir
        desktop_logs.log_event(
            self._logs,
            f"Batch queue started: {queued_count} queued track(s), "
            f"preset={settings.get('preset', 'fast')}, output={out_snapshot}",
        )
        self._broadcast()
        return self.snapshot()

    def pause(self) -> dict[str, typing.Any]:
        """Pause processing after the active item completes.

        Returns:
            Updated queue snapshot dictionary.
        """
        with self._lock:
            self._pause_event.set()
            if self._status == "running":
                self._status = "paused"
        desktop_logs.log_event(self._logs, "Batch queue paused", level="warning")
        self._broadcast()
        return self.snapshot()

    def cancel(self) -> dict[str, typing.Any]:
        """Cancel the active item and stop the batch queue.

        Returns:
            Updated queue snapshot dictionary.
        """
        with self._lock:
            self._cancel_event.set()
            self._pause_event.clear()
            self._status = "cancelled"
            for item in self._items:
                if item["status"] == "running":
                    item["status"] = "cancelled"
                    item["message"] = "Cancelled"
                    self._item_attempts.pop(str(item["id"]), None)
        desktop_logs.log_event(self._logs, "Batch queue cancelled", level="warning")
        self._broadcast()
        return self.snapshot()

    def retry_item(self, item_id: str) -> dict[str, typing.Any]:
        """Reset an errored or cancelled item back to ``queued``.

        Args:
            item_id: Queue item identifier to reset.

        Returns:
            Updated queue snapshot dictionary.
        """
        with self._lock:
            for item in self._items:
                if item["id"] == item_id:
                    if item["status"] == "running":
                        break
                    item["status"] = "queued"
                    item["progress"] = 0.0
                    item["stage"] = ""
                    item["message"] = "Queued"
                    item["error"] = None
                    self._item_attempts.pop(item_id, None)
                    break
        self._broadcast()
        return self.snapshot()

    def remove_item(self, item_id: str) -> dict[str, typing.Any]:
        """Remove a non-running item from the queue.

        Args:
            item_id: Queue item identifier to remove.

        Returns:
            Updated queue snapshot dictionary.
        """
        with self._lock:
            self._items = [
                item
                for item in self._items
                if item["id"] != item_id or item["status"] == "running"
            ]
        self._broadcast()
        return self.snapshot()

    def clear(self) -> dict[str, typing.Any]:
        """Clear all non-running items from the queue.

        Returns:
            Updated queue snapshot dictionary.
        """
        with self._lock:
            self._items = [item for item in self._items if item["status"] == "running"]
            if not self._items:
                self._status = "idle"
        self._broadcast()
        return self.snapshot()

    def get_completed_chart(self, chart_id: str) -> dict[str, typing.Any] | None:
        """Return a copy of a completed batch item's chart matching ``chart_id``.

        Args:
            chart_id: Completed chart identifier to look up.

        Returns:
            Copied chart payload dictionary, or ``None`` if not found.
        """
        with self._lock:
            for item in self._items:
                chart = item.get("chart")
                if item.get("chart_id") == chart_id and isinstance(chart, dict):
                    return dict(chart)
        return None

    def update_completed_chart(self, chart: dict[str, typing.Any]) -> bool:
        """Sync an updated chart payload back into any matching batch item.

        Args:
            chart: Updated chart payload containing an ``id`` field.

        Returns:
            ``True`` if a matching completed batch item was updated.
        """
        chart_id = str(chart.get("id", "")).strip()
        if not chart_id:
            return False
        updated = False
        with self._lock:
            for item in self._items:
                if item.get("chart_id") == chart_id and isinstance(
                    item.get("chart"), dict
                ):
                    item["chart"] = dict(chart)
                    updated = True
        if updated:
            self._broadcast()
        return updated

    def discard_completed_chart(self, chart_id: str) -> None:
        """Clear a deleted chart payload from matching batch items.

        Args:
            chart_id: Deleted chart identifier to detach.
        """
        changed = False
        with self._lock:
            for item in self._items:
                if item.get("chart_id") == chart_id and item.get("chart") is not None:
                    item["chart"] = None
                    changed = True
        if changed:
            self._broadcast()

    def prune_missing_completed_charts(
        self,
        exists_fn: collections.abc.Callable[
            [collections.abc.Mapping[str, typing.Any]], bool
        ],
    ) -> list[str]:
        """Clear completed batch items whose files no longer exist on disk.

        Args:
            exists_fn: Predicate returning ``True`` when a chart's files still exist.

        Returns:
            List of pruned chart identifiers.
        """
        pruned_ids: list[str] = []
        with self._lock:
            for item in self._items:
                chart = item.get("chart")
                if isinstance(chart, dict) and not exists_fn(chart):
                    item["chart"] = None
                    pruned_ids.append(
                        str(item.get("chart_id") or chart.get("id") or "")
                    )
        if pruned_ids:
            self._broadcast()
        return [cid for cid in pruned_ids if cid]

    def _run_loop(self, run_cancel_event: threading.Event) -> None:
        """Process queued items sequentially on a background worker thread.

        Args:
            run_cancel_event: Cancellation event scoped to this worker run.
        """
        current_thread = threading.current_thread()
        while True:
            while True:
                next_item: dict[str, typing.Any] | None = None
                attempt_id = ""
                stop_status: str | None = None
                with self._lock:
                    if run_cancel_event.is_set():
                        stop_status = "cancelled"
                    elif self._pause_event.is_set():
                        stop_status = "paused"
                    else:
                        for item in self._items:
                            if item["status"] == "queued":
                                attempt_id = uuid.uuid4().hex[:8]
                                self._item_attempts[str(item["id"])] = attempt_id
                                item["status"] = "running"
                                item["stage"] = "audio"
                                item["progress"] = 0.05
                                item["message"] = "Starting"
                                item["error"] = None
                                next_item = item
                                pack_name = self._pack_name
                                output_dir = self._output_dir
                                run_settings = dict(self._settings)
                                break
                        if next_item is None:
                            stop_status = "idle"
                    if stop_status is not None and self._worker is current_thread:
                        self._status = stop_status
                if stop_status is not None:
                    self._broadcast()
                    break

                assert next_item is not None
                self._broadcast()
                item_ref = next_item
                item_id = str(item_ref["id"])
                desktop_logs.log_event(
                    self._logs,
                    f"Batch item [{item_id}] started: {item_ref['filename']}",
                )

                def _owns_item_locked(
                    _id: str = item_id,
                    _attempt: str = attempt_id,
                    _item: dict[str, typing.Any] = item_ref,
                ) -> bool:
                    return (
                        self._item_attempts.get(_id) == _attempt
                        and _item["status"] == "running"
                    )

                q_stage_log_state: list[typing.Any] = [None, ""]

                def _on_stage(
                    stage_id: str,
                    progress: float,
                    message: str,
                    bpm: float | None,
                    *,
                    _item: dict[str, typing.Any] = item_ref,
                    _owns: collections.abc.Callable[[], bool] = _owns_item_locked,
                    _id: str = item_id,
                    _state: list[typing.Any] = q_stage_log_state,
                ) -> None:
                    log_line: str | None = None
                    with self._lock:
                        if not _owns():
                            return
                        _item["stage"] = stage_id
                        _item["progress"] = round(progress, 3)
                        _item["message"] = message
                        log_line = jobs_models.dedup_stage_log_line(
                            f"batch:{_id}", stage_id, message, bpm, _state
                        )
                    if log_line is not None:
                        desktop_logs.log_event(self._logs, log_line)
                    self._broadcast()

                try:
                    acquired = self._exec_lock.acquire(blocking=False)
                    if not acquired:
                        with self._lock:
                            if _owns_item_locked():
                                item_ref["message"] = (
                                    "Waiting for previous run to stop…"
                                )
                        self._broadcast()
                        while not acquired:
                            if run_cancel_event.is_set():
                                raise jobs_models.JobCancelledError(
                                    "Cancelled by user."
                                )
                            acquired = self._exec_lock.acquire(
                                timeout=jobs_models.LOCK_WAIT_POLL_SEC
                            )
                    try:
                        chart = jobs_exec.execute_single_generation(
                            audio_path=str(item_ref["audio_path"]),
                            output_dir=output_dir,
                            pack_name=pack_name or None,
                            evict_aux_models=False,
                            settings=run_settings,
                            session_cache=self._session_cache,
                            cancel_event=run_cancel_event,
                            on_stage=_on_stage,
                            register_media=self._register_media,
                            title=str(item_ref["title"]),
                            app_root=self._app_root,
                            pretrained_mod=self._pretrained_mod,
                            beat_tracking_mod=self._beat_tracking_mod,
                            generator_mod=self._generator_mod,
                            logs=self._logs,
                        )
                    finally:
                        self._exec_lock.release()
                    with self._lock:
                        if run_cancel_event.is_set() or not _owns_item_locked():
                            raise jobs_models.JobCancelledError("Cancelled by user.")
                    self._on_chart_created(chart)
                    with self._lock:
                        if run_cancel_event.is_set() or not _owns_item_locked():
                            raise jobs_models.JobCancelledError("Cancelled by user.")
                        self._item_attempts.pop(item_id, None)
                        item_ref["status"] = "done"
                        item_ref["stage"] = "export"
                        item_ref["progress"] = 1.0
                        item_ref["message"] = "Done"
                        item_ref["chart_id"] = chart["id"]
                        item_ref["chart"] = chart
                    desktop_logs.log_event(
                        self._logs,
                        f"Batch item [{item_id}] done: {chart.get('title', '')} "
                        f"({chart.get('bpm', '')} BPM) -> {chart.get('sm_path', '')}",
                    )
                except jobs_models.JobCancelledError:
                    desktop_logs.log_event(
                        self._logs,
                        f"Batch item [{item_id}] cancelled: {item_ref['filename']}",
                        level="warning",
                    )
                    with self._lock:
                        if _owns_item_locked():
                            self._item_attempts.pop(item_id, None)
                            item_ref["status"] = "cancelled"
                            item_ref["message"] = "Cancelled"
                except Exception as exc:  # noqa: BLE001
                    desktop_logs.log_exception(
                        self._logs,
                        f"Batch item [{item_id}] failed ({item_ref['filename']})",
                        exc,
                    )
                    with self._lock:
                        if _owns_item_locked():
                            self._item_attempts.pop(item_id, None)
                            item_ref["status"] = "error"
                            item_ref["error"] = str(exc)
                            item_ref["message"] = "Failed"
                self._broadcast()

            if self._exec_lock.acquire(blocking=False):
                try:
                    with self._lock:
                        is_current = self._worker is current_thread
                    if is_current:
                        desktop_models.release_aux_feature_models(evict=True)
                finally:
                    self._exec_lock.release()
            with self._lock:
                if (
                    self._worker is current_thread
                    and self._status == "running"
                    and not run_cancel_event.is_set()
                    and not self._pause_event.is_set()
                ):
                    continue
                if self._worker is current_thread:
                    self._worker = None
                return


__all__ = ["QueueManager"]
