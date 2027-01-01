"""Background single-song job runner and public facade for desktop jobs."""

from __future__ import annotations

import collections.abc
import pathlib
import queue
import threading
import time
import typing
import uuid

from stepcovnet.core import pretrained
from stepcovnet.desktop import accel as desktop_accel
from stepcovnet.desktop import jobs_exec, jobs_models, jobs_queue
from stepcovnet.desktop import logs as desktop_logs
from stepcovnet.desktop import models as desktop_models
from stepcovnet.desktop import online_jobs as desktop_online_jobs

STAGE_DEFS = jobs_models.STAGE_DEFS
JobCancelledError = jobs_models.JobCancelledError
discover_audio_files = jobs_models.discover_audio_files
resolve_warm_models = jobs_models.resolve_warm_models
execute_single_generation = jobs_exec.execute_single_generation
QueueManager = jobs_queue.QueueManager


def __getattr__(name: str) -> typing.Any:
    """Lazily resolve heavy ML modules on attribute access.

    Args:
        name: Module attribute name requested by callers.

    Returns:
        Lazily imported module object.

    Raises:
        AttributeError: If ``name`` is not a registered lazy module.
    """
    if name in jobs_models.LAZY_MODULES:
        mod = jobs_models.require_module(name)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class JobManager:
    """Single-song generation job manager with SSE event streaming."""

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
        self._jobs: dict[str, dict[str, typing.Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._subscribers: dict[
            str, list[queue.Queue[tuple[str, dict[str, typing.Any]] | None]]
        ] = {}
        self._active_job_id: str | None = None

    def is_running(self) -> bool:
        """Return ``True`` while a single-song generation job is active."""
        with self._lock:
            if self._active_job_id is None:
                return False
            snap = self._jobs.get(self._active_job_id)
            return snap is not None and snap.get("status") == "running"

    def get_active_job(self) -> dict[str, typing.Any] | None:
        """Return currently running job snapshot or ``None``."""
        with self._lock:
            if self._active_job_id is None:
                return None
            snap = self._jobs.get(self._active_job_id)
            return dict(snap) if snap is not None else None

    def get_job(self, job_id: str) -> dict[str, typing.Any] | None:
        """Return latest snapshot for ``job_id`` or ``None``.

        Args:
            job_id: Generation job identifier.

        Returns:
            Shallow copy of the job snapshot, or ``None`` if unknown.
        """
        with self._lock:
            snap = self._jobs.get(job_id)
            return dict(snap) if snap is not None else None

    def start_job(
        self,
        *,
        audio_path: str,
        output_dir: str = "",
        settings: dict[str, typing.Any],
        title: str | None = None,
        artist: str | None = None,
        subtitle: str | None = None,
        pack_name: str | None = None,
        turnstile_token: str = "",
    ) -> dict[str, typing.Any]:
        """Validate and launch a background single-song generation job.

        Args:
            audio_path: Input audio file path.
            output_dir: Optional output directory path. When blank and
                ``preview_dir`` is configured, stages an unsaved preview chart.
            settings: Merged settings dictionary.
            title: Optional song title override.
            artist: Optional artist override.
            subtitle: Optional subtitle override.
            pack_name: Optional pack folder inside ``output_dir``.
            turnstile_token: Optional Cloudflare Turnstile token required when
                ``settings["run_mode"] == "online"``.

        Returns:
            Initial job snapshot dictionary.

        Raises:
            ValueError: If ``audio_path`` is empty, ``output_dir`` is blank
                with no ``preview_dir``, or mode prerequisites are unmet.
        """
        if not str(output_dir or "").strip() and self._preview_dir is None:
            raise ValueError("Please choose an output folder.")
        if not str(audio_path or "").strip():
            raise ValueError("Please select an audio file.")
        if self._is_other_busy is not None and self._is_other_busy():
            raise ValueError("Batch queue is currently running.")
        run_mode = str(settings.get("run_mode") or "").strip().lower()
        if run_mode == "online":
            if not str(turnstile_token or "").strip():
                raise ValueError(
                    "Online verification is required before uploading. Please retry."
                )
        elif (
            self._generator_mod is None
            and not desktop_accel.is_offline_engine_installed()
        ):
            raise ValueError(
                "Offline AI engine is not installed yet. Install it in Models or "
                "switch to Online mode."
            )
        job_id = uuid.uuid4().hex[:12]
        cancel_event = threading.Event()
        snapshot: dict[str, typing.Any] = {
            "job_id": job_id,
            "status": "running",
            "stage": "audio",
            "stages": jobs_models.set_stage_state(
                jobs_models.make_initial_stages(), "audio"
            ),
            "progress": 0.0,
            "elapsed_sec": 0.0,
            "bpm": None,
            "message": "Starting",
            "error": None,
            "chart": None,
        }
        with self._lock:
            if self._active_job_id is not None:
                raise ValueError("Generation already in progress.")
            self._jobs[job_id] = snapshot
            self._cancel_events[job_id] = cancel_event
            self._subscribers[job_id] = []
            self._active_job_id = job_id

        worker = threading.Thread(
            target=self._run_job,
            kwargs={
                "job_id": job_id,
                "audio_path": audio_path,
                "output_dir": output_dir,
                "settings": dict(settings),
                "title": title,
                "artist": artist,
                "subtitle": subtitle,
                "pack_name": pack_name,
                "turnstile_token": str(turnstile_token or "").strip(),
                "cancel_event": cancel_event,
            },
            daemon=True,
        )
        mode_label = run_mode or "offline"
        preset_val = str(settings.get("preset") or "fast")
        diffs = settings.get("difficulties")
        diffs_label = (
            ",".join(str(d) for d in diffs)
            if isinstance(diffs, (list, tuple)) and diffs
            else "all"
        )
        bpm_val = settings.get("bpm")
        bpm_label = str(bpm_val) if bpm_val not in (None, "") else "auto"
        out_label = str(output_dir or "").strip() or "preview"
        desktop_logs.log_event(
            self._logs,
            f"Started generation [{job_id}]: {pathlib.Path(audio_path).name} "
            f"(mode={mode_label}, preset={preset_val}, diffs={diffs_label}, "
            f"bpm={bpm_label}, output={out_label})",
        )
        worker.start()
        return dict(snapshot)

    def cancel_job(self, job_id: str) -> dict[str, typing.Any] | None:
        """Signal cooperative cancellation and immediately notify subscribers.

        Args:
            job_id: Generation job identifier to cancel.

        Returns:
            Updated job snapshot, or ``None`` if ``job_id`` is unknown.
        """
        with self._lock:
            snap = self._jobs.get(job_id)
            if snap is None:
                return None
            was_running = snap.get("status") == "running"
            self._cancel_events[job_id].set()
        if was_running:
            self._emit(
                job_id,
                "cancelled",
                finish=True,
                status="cancelled",
                message="Cancelled",
            )
        return self.get_job(job_id)

    def subscribe(
        self, job_id: str
    ) -> queue.Queue[tuple[str, dict[str, typing.Any]] | None] | None:
        """Subscribe to SSE events for ``job_id``.

        Args:
            job_id: Generation job identifier.

        Returns:
            Event queue seeded with the current snapshot, or ``None`` if unknown.
        """
        q: queue.Queue[tuple[str, dict[str, typing.Any]] | None] = queue.Queue()
        with self._lock:
            snap = self._jobs.get(job_id)
            if snap is None:
                return None
            ev_name = "stage" if snap["status"] == "running" else str(snap["status"])
            q.put((ev_name, dict(snap)))
            if snap["status"] != "running":
                q.put(None)
            else:
                self._subscribers.setdefault(job_id, []).append(q)
        return q

    def unsubscribe(
        self,
        job_id: str,
        q: queue.Queue[tuple[str, dict[str, typing.Any]] | None],
    ) -> None:
        """Remove subscriber queue from ``job_id``.

        Args:
            job_id: Generation job identifier.
            q: Subscriber queue previously returned by :meth:`subscribe`.
        """
        with self._lock:
            subs = self._subscribers.get(job_id)
            if subs and q in subs:
                subs.remove(q)

    def _emit(
        self,
        job_id: str,
        event_name: str,
        *,
        finish: bool = False,
        **updates: typing.Any,
    ) -> None:
        """Apply updates to job snapshot and notify all subscribers.

        Args:
            job_id: Generation job identifier.
            event_name: SSE event name to broadcast.
            finish: Whether this event terminates the job stream.
            **updates: Snapshot fields to update prior to broadcasting.
        """
        with self._lock:
            snap = self._jobs[job_id]
            if snap.get("status") != "running":
                return
            snap.update(updates)
            payload = dict(snap)
            subs = list(self._subscribers.get(job_id, []))
            if finish:
                self._subscribers[job_id] = []
                self._active_job_id = None
        for q in subs:
            q.put((event_name, payload))
            if finish:
                q.put(None)

    def _run_job(
        self,
        *,
        job_id: str,
        audio_path: str,
        output_dir: str,
        settings: dict[str, typing.Any],
        title: str | None,
        artist: str | None,
        subtitle: str | None,
        pack_name: str | None,
        turnstile_token: str = "",
        cancel_event: threading.Event,
    ) -> None:
        """Run generation work with periodic elapsed timer heartbeats.

        Args:
            job_id: Generation job identifier.
            audio_path: Input audio file path.
            output_dir: Output directory path or blank string for preview staging.
            settings: Merged generation settings dictionary.
            title: Optional song title override.
            artist: Optional artist override.
            subtitle: Optional subtitle override.
            pack_name: Optional pack subfolder name.
            turnstile_token: Cloudflare Turnstile token for online runs.
            cancel_event: Cooperative cancellation signal.
        """
        start_ts = time.monotonic()
        done_flag = threading.Event()
        stage_log_state: list[typing.Any] = [None, ""]

        def _heartbeat() -> None:
            while not done_flag.wait(0.5):
                self._emit(
                    job_id,
                    "heartbeat",
                    elapsed_sec=round(time.monotonic() - start_ts, 2),
                )

        hb_thread = threading.Thread(target=_heartbeat, daemon=True)
        hb_thread.start()

        def _on_stage(
            stage_id: str, progress: float, message: str, bpm: float | None
        ) -> None:
            with self._lock:
                cur_stages = list(self._jobs[job_id]["stages"])
                cur_bpm = self._jobs[job_id]["bpm"]
                log_line = jobs_models.dedup_stage_log_line(
                    job_id, stage_id, message, bpm, stage_log_state
                )
            if log_line is not None:
                desktop_logs.log_event(self._logs, log_line)
            updates: dict[str, typing.Any] = {
                "stage": stage_id,
                "stages": jobs_models.set_stage_state(
                    cur_stages, stage_id, stage_progress=0.5
                ),
                "progress": round(progress, 3),
                "elapsed_sec": round(time.monotonic() - start_ts, 2),
                "message": message,
            }
            if bpm is not None:
                updates["bpm"] = bpm
            elif cur_bpm is not None:
                updates["bpm"] = cur_bpm
            self._emit(job_id, "stage", **updates)

        try:
            acquired = self._exec_lock.acquire(blocking=False)
            if not acquired:
                self._emit(
                    job_id,
                    "stage",
                    stage="audio",
                    progress=0.02,
                    elapsed_sec=round(time.monotonic() - start_ts, 2),
                    message="Waiting for previous run to stop…",
                )
                while not acquired:
                    if cancel_event.is_set():
                        raise JobCancelledError("Cancelled by user.")
                    acquired = self._exec_lock.acquire(
                        timeout=jobs_models.LOCK_WAIT_POLL_SEC
                    )
            try:
                if str(settings.get("run_mode") or "").strip().lower() == "online":
                    chart = desktop_online_jobs.execute_online_generation(
                        audio_path=audio_path,
                        output_dir=output_dir,
                        settings=settings,
                        cancel_event=cancel_event,
                        on_stage=_on_stage,
                        register_media=self._register_media,
                        turnstile_token=turnstile_token,
                        title=title,
                        artist=artist,
                        subtitle=subtitle,
                        pack_name=pack_name,
                        preview_dir=self._preview_dir,
                        logs=self._logs,
                    )
                else:
                    chart = jobs_exec.execute_single_generation(
                        audio_path=audio_path,
                        output_dir=output_dir,
                        settings=settings,
                        session_cache=self._session_cache,
                        cancel_event=cancel_event,
                        on_stage=_on_stage,
                        register_media=self._register_media,
                        title=title,
                        artist=artist,
                        subtitle=subtitle,
                        pack_name=pack_name,
                        preview_dir=self._preview_dir,
                        app_root=self._app_root,
                        pretrained_mod=self._pretrained_mod,
                        beat_tracking_mod=self._beat_tracking_mod,
                        generator_mod=self._generator_mod,
                        logs=self._logs,
                    )
            finally:
                self._exec_lock.release()
            if cancel_event.is_set():
                raise JobCancelledError("Cancelled by user.")
            self._on_chart_created(chart)
            if cancel_event.is_set():
                raise JobCancelledError("Cancelled by user.")
            final_stages = jobs_models.set_stage_state(
                jobs_models.make_initial_stages(), "export", stage_status="done"
            )
            elapsed_done = round(time.monotonic() - start_ts, 2)
            n_charts = len(chart.get("difficulties") or ())
            play_errs = int(chart.get("playability_errors") or 0)
            desktop_logs.log_event(
                self._logs,
                f"Generation complete [{job_id}] in {elapsed_done:.1f}s: "
                f"{chart.get('title', '')} ({chart.get('bpm', '')} BPM, {n_charts} chart(s), "
                f"{play_errs} playability issue(s)) -> {chart.get('sm_path', '')}",
            )
            self._emit(
                job_id,
                "done",
                finish=True,
                status="done",
                stage="export",
                stages=final_stages,
                progress=1.0,
                elapsed_sec=elapsed_done,
                bpm=chart["bpm"],
                message="Chart ready",
                chart=chart,
            )
        except (JobCancelledError, desktop_online_jobs.OnlineJobCancelledError):
            elapsed_cancel = round(time.monotonic() - start_ts, 2)
            desktop_logs.log_event(
                self._logs,
                f"Generation cancelled [{job_id}] after {elapsed_cancel:.1f}s",
                level="warning",
            )
            self._emit(
                job_id,
                "cancelled",
                finish=True,
                status="cancelled",
                elapsed_sec=elapsed_cancel,
                message="Cancelled",
            )
        except Exception as exc:  # noqa: BLE001
            elapsed_err = round(time.monotonic() - start_ts, 2)
            if cancel_event.is_set():
                desktop_logs.log_event(
                    self._logs,
                    f"Generation cancelled [{job_id}] after {elapsed_err:.1f}s",
                    level="warning",
                )
                self._emit(
                    job_id,
                    "cancelled",
                    finish=True,
                    status="cancelled",
                    elapsed_sec=elapsed_err,
                    message="Cancelled",
                )
                return
            with self._lock:
                cur_stage = str(self._jobs[job_id]["stage"])
                cur_stages = list(self._jobs[job_id]["stages"])
            desktop_logs.log_exception(
                self._logs,
                f"Generation failed [{job_id}] at stage '{cur_stage}' after {elapsed_err:.1f}s",
                exc,
            )
            self._emit(
                job_id,
                "error",
                finish=True,
                status="error",
                stages=jobs_models.set_stage_state(
                    cur_stages, cur_stage, stage_status="error", stage_progress=0.0
                ),
                elapsed_sec=elapsed_err,
                error=str(exc),
                message="Generation failed",
            )
        finally:
            done_flag.set()


__all__ = [
    "JobCancelledError",
    "JobManager",
    "QueueManager",
    "STAGE_DEFS",
    "discover_audio_files",
    "execute_single_generation",
    "resolve_warm_models",
]
