"""Desktop Studio preferences, recent charts, media whitelist, and track probe."""

from __future__ import annotations

import collections.abc
import pathlib
import threading
import typing
import uuid

from stepcovnet.core import audio_metadata, pretrained  # noqa: F401
from stepcovnet.desktop import accel as desktop_accel
from stepcovnet.desktop import jobs as desktop_jobs
from stepcovnet.desktop import logs as desktop_logs
from stepcovnet.desktop import models as desktop_models
from stepcovnet.desktop import online_jobs as desktop_online_jobs
from stepcovnet.desktop import sm as desktop_sm
from stepcovnet.desktop import state_media, state_prefs
from stepcovnet.desktop import updates as desktop_updates
from stepcovnet.generator import preset_loading, presets  # noqa: F401

ALL_DIFFICULTIES = state_prefs.ALL_DIFFICULTIES
DesktopPrefs = state_prefs.DesktopPrefs
DesktopSettings = state_prefs.DesktopSettings
PREFS_FILENAME = state_prefs.PREFS_FILENAME
load_prefs = state_prefs.load_prefs
normalize_difficulties = state_prefs.normalize_difficulties
normalize_run_mode = state_prefs.normalize_run_mode
save_prefs = state_prefs.save_prefs
select_default_preset = state_prefs.select_default_preset

MAX_RECENT_CHARTS = state_media.MAX_RECENT_CHARTS
MediaRegistry = state_media.MediaRegistry
RECENT_FILENAME = state_media.RECENT_FILENAME
RecentChartsStore = state_media.RecentChartsStore
inspect_track = state_media.inspect_track


def __getattr__(name: str) -> typing.Any:
    """Lazily resolve ``sm_media`` on attribute access."""
    if name == "sm_media":
        return state_media.require_sm_media()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class DesktopState:
    """Aggregate runtime container for the StepCOVNet Desktop Studio backend."""

    def __init__(
        self,
        *,
        app_root: str | pathlib.Path | None = None,
        cache_dir: str | pathlib.Path | None = None,
        token: str = "",
        generator_mod: typing.Any = None,
        beat_tracking_mod: typing.Any = None,
        pretrained_mod: typing.Any = pretrained,
    ) -> None:
        self.app_root = desktop_models.resolve_app_root(app_root)
        self.cache_dir = (
            pathlib.Path(cache_dir).resolve()
            if cache_dir is not None
            else pretrained.get_default_cache_dir()
        )
        self._prefs_lock = threading.Lock()
        self._preview_lock = threading.Lock()
        self._exec_lock = threading.Lock()
        self._model_op_lock = threading.RLock()
        self._active_model_op: str | None = None
        self._session_charts: dict[str, dict[str, typing.Any]] = {}
        self._close_window_cb: collections.abc.Callable[[], None] | None = None
        self._token = token
        self.logs = desktop_logs.DesktopLogBuffer(token_getter=lambda: self._token)
        self.prefs = load_prefs(self.cache_dir)
        self.media = MediaRegistry(token=token)
        self.session_cache = desktop_models.ModelSessionCache()
        self.recent_charts = RecentChartsStore(cache_dir=self.cache_dir)

        self.downloads = desktop_models.ModelDownloadManager(
            app_root=self.app_root,
            custom_paths_getter=self.custom_model_paths,
            logs=self.logs,
        )
        self.accel = desktop_accel.TorchBackendManager(
            app_root=self.app_root,
            close_window_getter=lambda: self._close_window_cb,
            logs=self.logs,
        )
        self.jobs = desktop_jobs.JobManager(
            self.session_cache,
            self.media.media_url,
            self.record_chart,
            app_root=self.app_root,
            preview_dir=self.cache_dir / "previews",
            generator_mod=generator_mod,
            beat_tracking_mod=beat_tracking_mod,
            pretrained_mod=pretrained_mod,
            is_other_busy=lambda: (
                self.queue.is_running()
                or self.downloads.is_running()
                or self.is_model_op_active()
            ),
            exec_lock=self._exec_lock,
            logs=self.logs,
        )
        self.queue = desktop_jobs.QueueManager(
            self.session_cache,
            self.media.media_url,
            self.record_chart,
            app_root=self.app_root,
            generator_mod=generator_mod,
            beat_tracking_mod=beat_tracking_mod,
            pretrained_mod=pretrained_mod,
            is_other_busy=lambda: (
                self.jobs.is_running()
                or self.downloads.is_running()
                or self.is_model_op_active()
            ),
            exec_lock=self._exec_lock,
            logs=self.logs,
        )

    def custom_model_paths(self) -> tuple[str, str]:
        """Return a consistent ``(onset, arrow)`` snapshot of custom checkpoint paths."""
        with self._prefs_lock:
            settings_snap = self.prefs.settings
        return (settings_snap.onset_model_path, settings_snap.arrow_model_path)

    def try_acquire_exec_lock(self) -> bool:
        """Attempt a non-blocking acquire of the shared generation execution lock."""
        return self._exec_lock.acquire(blocking=False)

    def release_exec_lock(self) -> None:
        """Release the shared generation execution lock."""
        self._exec_lock.release()

    def admission_lock(self) -> threading.RLock:
        """Return the re-entrant lock serializing job/queue/model-op admission."""
        return self._model_op_lock

    def is_model_op_active(self) -> bool:
        """Return ``True`` while a model download, import, or removal is reserved."""
        with self._model_op_lock:
            return self._active_model_op is not None

    def try_acquire_model_op(self, op_name: str) -> str | None:
        """Atomically reserve exclusive model mutation and return an ownership token."""
        token = f"{op_name}:{uuid.uuid4().hex[:8]}"
        with self._model_op_lock:
            if self._active_model_op is not None:
                return None
            self._active_model_op = token
            return token

    def release_model_op(self, token: str) -> None:
        """Release an active model mutation reservation matching ``token``."""
        with self._model_op_lock:
            if self._active_model_op == token:
                self._active_model_op = None

    def _stash_session_charts_locked(
        self, items: collections.abc.Iterable[dict[str, typing.Any]]
    ) -> None:
        """Retain dismissed recents in bounded session lookup (caller holds ``_preview_lock``)."""
        for item in items:
            cid = str(item.get("id", ""))
            if cid:
                self._session_charts[cid] = item
        while len(self._session_charts) > 16:
            oldest_key = next(iter(self._session_charts))
            del self._session_charts[oldest_key]

    def record_chart(self, chart: dict[str, typing.Any]) -> None:
        """Store generated (saved or preview) charts in recent history."""
        chart_id = str(chart.get("id", ""))
        with self._preview_lock:
            self._session_charts.pop(chart_id, None)
            self._stash_session_charts_locked(self.recent_charts.upsert(chart))
        self.queue.update_completed_chart(chart)

    def update_chart_record(self, chart: dict[str, typing.Any]) -> None:
        """Update an existing chart record without resurrecting dismissed recents."""
        chart_id = str(chart.get("id", ""))
        in_queue = self.queue.get_completed_chart(chart_id) is not None
        with self._preview_lock:
            in_recent = self.recent_charts.get(chart_id) is not None
            if not in_recent and (chart_id in self._session_charts or in_queue):
                self._stash_session_charts_locked((dict(chart),))
            else:
                self._session_charts.pop(chart_id, None)
                self._stash_session_charts_locked(self.recent_charts.upsert(chart))
        self.queue.update_completed_chart(chart)

    def remove_recent(self, chart_id: str) -> bool:
        """Remove ``chart_id`` from recent history while keeping active session lookup."""
        with self._preview_lock:
            existing = self.recent_charts.pop(chart_id)
            if existing is None:
                return False
            self._stash_session_charts_locked((existing,))
            return True

    def clear_recent(self) -> int:
        """Clear persisted recent history while keeping active session lookup."""
        with self._preview_lock:
            existing_items = self.recent_charts.drain()
            if not existing_items:
                return 0
            self._stash_session_charts_locked(existing_items)
            return len(existing_items)

    def prune_missing_charts(
        self,
    ) -> tuple[list[dict[str, typing.Any]], list[str]]:
        """Drop missing charts from recents/session/batch; return ``(recents, pruned_ids)``."""
        with self._preview_lock:
            pruned_recent = self.recent_charts.prune_missing()
            stale_session = [
                cid
                for cid, rec in self._session_charts.items()
                if not RecentChartsStore.entry_exists_on_disk(rec)
            ]
            for cid in stale_session:
                self._session_charts.pop(cid, None)
            remaining = self.recent_charts.list()
        pruned_queue = self.queue.prune_missing_completed_charts(
            RecentChartsStore.entry_exists_on_disk
        )
        pruned_ids = list(
            dict.fromkeys(
                cid for cid in (*pruned_recent, *stale_session, *pruned_queue) if cid
            )
        )
        return [self.hydrate_chart(c) for c in remaining], pruned_ids

    def discard_chart(self, chart_id: str) -> None:
        """Forget ``chart_id`` from recents and in-memory caches (e.g. deleted files)."""
        with self._preview_lock:
            self.recent_charts.remove(chart_id)
            self._session_charts.pop(chart_id, None)
        self.queue.discard_completed_chart(chart_id)

    def get_chart(self, chart_id: str) -> dict[str, typing.Any] | None:
        """Return chart record from recents, active session cache, or batch queue."""
        recent = self.recent_charts.get(chart_id)
        if recent is not None:
            return recent
        with self._preview_lock:
            session_rec = self._session_charts.get(chart_id)
            if session_rec is not None:
                return dict(session_rec)
        return self.queue.get_completed_chart(chart_id)

    def save_chart(
        self,
        chart_id: str,
        output_dir: str,
        *,
        export_song_folder: bool | None = None,
    ) -> dict[str, typing.Any] | None:
        """Persist a previewed or existing chart into ``output_dir``."""
        chart = self.get_chart(chart_id)
        if chart is None:
            return None
        use_folder = (
            bool(self.prefs.settings.export_song_folder)
            if export_song_folder is None
            else bool(export_song_folder)
        )
        saved = desktop_sm.save_chart_to_folder(
            chart,
            output_dir,
            export_song_folder=use_folder,
            register_media=self.media.media_url,
        )
        hydrated = self.hydrate_chart(saved)
        self.record_chart(hydrated)
        return hydrated

    def set_token(self, token: str) -> None:
        """Update session auth token used on generated media URLs."""
        self._token = token
        self.media.set_token(token)

    @property
    def close_window_callback(self) -> collections.abc.Callable[[], None] | None:
        """Return currently registered native window close callback, if any."""
        return self._close_window_cb

    def set_close_window_callback(
        self, callback: collections.abc.Callable[[], None] | None
    ) -> None:
        """Register native window close callback for Windows runtime relaunches."""
        self._close_window_cb = callback

    def update_prefs(
        self, patch: collections.abc.Mapping[str, typing.Any]
    ) -> DesktopPrefs:
        """Apply a partial update to preferences and persist atomically."""
        with self._prefs_lock:
            merged = self.prefs.to_dict()
            for key in (
                "remember_output_folder",
                "walkthrough_completed",
                "pending_offline_preset",
                "window_width",
                "window_height",
                "window_x",
                "window_y",
                "saved_output_dir",
            ):
                if key in patch:
                    merged[key] = patch[key]
            if isinstance(patch.get("settings"), collections.abc.Mapping):
                cur_settings = dict(merged["settings"])
                cur_settings.update(dict(patch["settings"]))
                merged["settings"] = cur_settings
            updated = DesktopPrefs.from_dict(merged)
            save_prefs(updated, self.cache_dir)
            self.prefs = updated
            return updated

    def merged_settings(
        self, overrides: collections.abc.Mapping[str, typing.Any] | None = None
    ) -> dict[str, typing.Any]:
        """Return persisted settings merged with optional per-request overrides."""
        with self._prefs_lock:
            base = self.prefs.settings.to_dict()
        if overrides:
            base.update(dict(overrides))
        return DesktopSettings.from_dict(base).to_dict()

    def hydrate_chart(self, chart: dict[str, typing.Any]) -> dict[str, typing.Any]:
        """Re-read ``sm_text`` and refresh registered media URLs for ``chart``."""
        record = dict(chart)
        record.setdefault("saved", True)
        sm_path_raw = str(record.get("sm_path", "")).strip()
        if sm_path_raw:
            sm_path = pathlib.Path(sm_path_raw)
            if sm_path.is_file():
                sm_text = sm_path.read_text(encoding="utf-8")
                record["sm_text"] = sm_text
                if sm_path.suffix.lower() == ".sm":
                    if not record.get("difficulties"):
                        record["difficulties"] = desktop_sm.summarize_sm_difficulties(
                            sm_text
                        )
                        record["playability_errors"] = sum(
                            int(d.get("validity_errors", 0))
                            for d in record["difficulties"]
                        )
                    elif "playability_errors" not in record:
                        record["playability_errors"] = sum(
                            int(d.get("validity_errors", 0))
                            for d in desktop_sm.summarize_sm_difficulties(sm_text)
                        )
                    record["genre"] = desktop_sm.read_sm_tag(sm_text, "GENRE")
                    record["credit"] = desktop_sm.read_sm_tag(sm_text, "CREDIT") or str(
                        record.get("credit") or "StepCOVNet"
                    )
                    record["sample_start_sec"] = round(
                        desktop_sm.read_sm_float_tag(sm_text, "SAMPLESTART", 0.0), 3
                    )
                    record["sample_length_sec"] = round(
                        desktop_sm.read_sm_float_tag(sm_text, "SAMPLELENGTH", 15.0), 3
                    )
        audio_raw = str(record.get("audio_path", "")).strip()
        if audio_raw and pathlib.Path(audio_raw).is_file():
            record["audio_url"] = self.media.media_url(audio_raw)
        song_dir_raw = str(record.get("song_dir", "")).strip()
        if song_dir_raw:
            art_urls = desktop_sm.resolve_song_dir_art_urls(
                song_dir_raw,
                str(record.get("sm_text", "")),
                self.media.media_url,
            )
            record.update(art_urls)
        return record

    def bootstrap_payload(
        self,
        *,
        token: str = "",
        fast: bool = True,
    ) -> dict[str, typing.Any]:
        """Return initial state bundle for ``GET /api/bootstrap``."""
        with self._prefs_lock:
            prefs_dict = self.prefs.to_dict()
            force_cpu = bool(self.prefs.settings.force_cpu)
        recent, _ = self.prune_missing_charts()
        models = desktop_models.get_models_overview(
            self.session_cache,
            app_root=self.app_root,
            force_cpu=force_cpu,
            fast=fast,
            cache_dir=self.cache_dir,
        )
        try:
            cloud_api_url = desktop_online_jobs.resolve_cloud_api_url()
        except ValueError:
            cloud_api_url = desktop_online_jobs.DEFAULT_CLOUD_API_URL
        return {
            "prefs": prefs_dict,
            "recent_charts": recent,
            "models": models,
            "queue": self.queue.snapshot(),
            "active_job": self.jobs.get_active_job(),
            "server_token": token,
            "cloud_api_url": cloud_api_url,
            "release_channel": desktop_updates.resolve_release_channel(self.app_root),
        }


# Clean public re-exports of sibling desktop modules.
JobManager = desktop_jobs.JobManager
ModelSessionCache = desktop_models.ModelSessionCache
QueueManager = desktop_jobs.QueueManager
apply_quick_polish = desktop_sm.apply_quick_polish
export_chart_zip = desktop_sm.export_chart_zip
get_models_overview = desktop_models.get_models_overview
import_local_models_folder = desktop_models.import_local_models_folder
summarize_sm_difficulties = desktop_sm.summarize_sm_difficulties

__all__ = [
    "ALL_DIFFICULTIES",
    "DesktopPrefs",
    "DesktopSettings",
    "DesktopState",
    "JobManager",
    "MAX_RECENT_CHARTS",
    "MediaRegistry",
    "ModelSessionCache",
    "PREFS_FILENAME",
    "QueueManager",
    "RECENT_FILENAME",
    "RecentChartsStore",
    "apply_quick_polish",
    "export_chart_zip",
    "get_models_overview",
    "import_local_models_folder",
    "inspect_track",
    "load_prefs",
    "normalize_difficulties",
    "normalize_run_mode",
    "save_prefs",
    "select_default_preset",
    "summarize_sm_difficulties",
]
