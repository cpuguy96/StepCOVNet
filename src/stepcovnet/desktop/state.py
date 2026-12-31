"""Desktop Studio preferences, recent charts, media whitelist, and track probe."""

from __future__ import annotations

import collections.abc
import dataclasses
import hashlib
import importlib
import json
import mimetypes
import pathlib
import threading
import typing
import uuid

from stepcovnet.core import audio_metadata, pretrained
from stepcovnet.desktop import accel as desktop_accel
from stepcovnet.desktop import jobs as desktop_jobs
from stepcovnet.desktop import logs as desktop_logs
from stepcovnet.desktop import models as desktop_models
from stepcovnet.desktop import online_jobs as desktop_online_jobs
from stepcovnet.desktop import sm as desktop_sm
from stepcovnet.desktop import updates as desktop_updates
from stepcovnet.generator import preset_loading, presets


def _require_sm_media() -> typing.Any:
    """Return ``stepcovnet.generator.media`` lazily on first track inspection."""
    existing = globals().get("sm_media")
    if existing is not None:
        return existing
    mod = importlib.import_module("stepcovnet.generator.media")
    globals()["sm_media"] = mod
    return mod


def __getattr__(name: str) -> typing.Any:
    """Lazily resolve ``sm_media`` on attribute access."""
    if name == "sm_media":
        return _require_sm_media()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


MAX_RECENT_CHARTS = 12
PREFS_FILENAME = "desktop_prefs.json"
RECENT_FILENAME = "recent_charts.json"
ALL_DIFFICULTIES: tuple[str, ...] = (
    "Beginner",
    "Easy",
    "Medium",
    "Hard",
    "Challenge",
)


def normalize_difficulties(raw: typing.Any) -> list[str]:
    """Normalize a difficulty selection into canonical order, never empty."""
    if not isinstance(raw, (list, tuple)):
        return list(ALL_DIFFICULTIES)
    wanted = {str(item).strip().lower() for item in raw if str(item).strip()}
    selected = [name for name in ALL_DIFFICULTIES if name.lower() in wanted]
    return selected if selected else list(ALL_DIFFICULTIES)


_EXTRA_MIME_TYPES: dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def normalize_run_mode(
    raw: typing.Any, *, offline_installed: bool | None = None
) -> str:
    """Normalize ``run_mode`` to ``"online"`` or ``"offline"``.

    When unset or invalid, defaults to ``"offline"`` if the local ML engine is
    installed and ``"online"`` in thin Online-only desktop installs.
    """
    cleaned = str(raw or "").strip().lower()
    if cleaned in {"online", "offline"}:
        return cleaned
    installed = (
        desktop_accel.is_offline_engine_installed()
        if offline_installed is None
        else bool(offline_installed)
    )
    return "offline" if installed else "online"


def select_default_preset() -> str:
    """Choose the best initial preset preferring locally ready checkpoints.

    Returns:
        ``"fast"`` if available locally, else ``"champion"`` if ready, else
        ``"default"``.
    """
    available = presets.list_presets()
    for candidate in ("fast", "champion"):
        if candidate in available and preset_loading.preset_checkpoints_available(
            candidate
        ):
            return candidate
    if "fast" in available:
        return "fast"
    return "default"


@dataclasses.dataclass
class DesktopSettings:
    """Generation settings persisted inside :class:`DesktopPrefs`.

    Attributes:
        preset: Active preset key (``"fast"``, ``"champion"``, or ``"custom"``).
        run_mode: Generation execution mode (``"online"`` or ``"offline"``).
        difficulties: Selected StepMania difficulties in canonical order.
        export_song_folder: Whether to export a playable StepMania song folder.
        force_cpu: Force CPU inference even when CUDA/MPS is present.
        onset_model_path: Optional custom onset ``.pt`` checkpoint path.
        arrow_model_path: Optional custom arrow ``.pt`` checkpoint path.
        bpm: Optional explicit BPM override.
    """

    preset: str = "fast"
    run_mode: str = dataclasses.field(default_factory=lambda: normalize_run_mode(""))
    difficulties: list[str] = dataclasses.field(
        default_factory=lambda: list(ALL_DIFFICULTIES)
    )
    export_song_folder: bool = True
    force_cpu: bool = False
    onset_model_path: str = ""
    arrow_model_path: str = ""
    bpm: int | None = None

    def to_dict(self) -> dict[str, typing.Any]:
        """Serialize settings into a JSON-compatible dictionary."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, typing.Any] | None) -> DesktopSettings:
        """Build settings from a partial mapping, clamping unknown values."""
        data = raw or {}
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        kwargs: dict[str, typing.Any] = {}
        for key in valid_fields:
            if key not in data:
                continue
            val = data[key]
            if key == "bpm":
                if val in (None, ""):
                    kwargs[key] = None
                else:
                    try:
                        parsed = int(val)
                        kwargs[key] = parsed if 1 <= parsed <= 9999 else None
                    except (TypeError, ValueError):
                        kwargs[key] = None
            elif key == "difficulties":
                kwargs[key] = normalize_difficulties(val)
            elif key == "run_mode":
                kwargs[key] = normalize_run_mode(val)
            elif key in {"export_song_folder", "force_cpu"}:
                kwargs[key] = bool(val)
            else:
                kwargs[key] = "" if val is None else str(val).strip()
        return cls(**kwargs)


@dataclasses.dataclass
class DesktopPrefs:
    """Persisted Desktop Studio preferences stored under ``<cache_dir>``.

    Attributes:
        remember_output_folder: Opt-in flag to remember the chosen output folder
            (defaults to ``False`` — output folder is never auto-guessed).
        saved_output_dir: User-chosen output directory saved only when
            ``remember_output_folder`` is ``True`` (defaults to ``""``).
        walkthrough_completed: Whether the 3-step Get Started walkthrough was
            completed or skipped.
        window_width: Remembered window width in pixels.
        window_height: Remembered window height in pixels.
        window_x: Optional remembered window X coordinate.
        window_y: Optional remembered window Y coordinate.
        settings: Nested :class:`DesktopSettings` defaults.
    """

    remember_output_folder: bool = False
    saved_output_dir: str = ""
    walkthrough_completed: bool = False
    pending_offline_preset: str = ""
    window_width: int = 1240
    window_height: int = 800
    window_x: int | None = None
    window_y: int | None = None
    settings: DesktopSettings = dataclasses.field(default_factory=DesktopSettings)

    def to_dict(self) -> dict[str, typing.Any]:
        """Serialize preferences into a JSON-compatible dictionary."""
        return {
            "remember_output_folder": self.remember_output_folder,
            "saved_output_dir": (
                self.saved_output_dir if self.remember_output_folder else ""
            ),
            "walkthrough_completed": self.walkthrough_completed,
            "pending_offline_preset": self.pending_offline_preset,
            "window_width": int(self.window_width),
            "window_height": int(self.window_height),
            "window_x": self.window_x,
            "window_y": self.window_y,
            "settings": {**self.settings.to_dict(), "bpm": None},
        }

    @classmethod
    def from_dict(cls, raw: dict[str, typing.Any] | None) -> DesktopPrefs:
        """Build :class:`DesktopPrefs` safely from a JSON dictionary."""
        data = raw or {}
        remember = bool(data.get("remember_output_folder", False))
        saved_dir = str(data.get("saved_output_dir") or "").strip() if remember else ""
        walkthrough = bool(data.get("walkthrough_completed", False))
        raw_pending = str(data.get("pending_offline_preset") or "").strip().lower()
        pending_preset = raw_pending if raw_pending in {"fast", "champion"} else ""
        try:
            width = max(940, int(data.get("window_width", 1240)))
        except (TypeError, ValueError):
            width = 1240
        try:
            height = max(640, int(data.get("window_height", 800)))
        except (TypeError, ValueError):
            height = 800
        raw_x = data.get("window_x")
        raw_y = data.get("window_y")
        win_x = (
            int(raw_x)
            if isinstance(raw_x, int) and not isinstance(raw_x, bool)
            else None
        )
        win_y = (
            int(raw_y)
            if isinstance(raw_y, int) and not isinstance(raw_y, bool)
            else None
        )
        settings = DesktopSettings.from_dict(
            data.get("settings") if isinstance(data.get("settings"), dict) else None
        )
        return cls(
            remember_output_folder=remember,
            saved_output_dir=saved_dir,
            walkthrough_completed=walkthrough,
            pending_offline_preset=pending_preset,
            window_width=width,
            window_height=height,
            window_x=win_x,
            window_y=win_y,
            settings=settings,
        )


def _prefs_path(cache_dir: pathlib.Path | None = None) -> pathlib.Path:
    """Return path to ``desktop_prefs.json``."""
    base = cache_dir if cache_dir is not None else pretrained.get_default_cache_dir()
    return base / PREFS_FILENAME


def _recent_path(cache_dir: pathlib.Path | None = None) -> pathlib.Path:
    """Return path to ``recent_charts.json``."""
    base = cache_dir if cache_dir is not None else pretrained.get_default_cache_dir()
    return base / RECENT_FILENAME


def load_prefs(cache_dir: pathlib.Path | None = None) -> DesktopPrefs:
    """Load :class:`DesktopPrefs` from disk, returning safe defaults if missing.

    Args:
        cache_dir: Optional cache directory override.

    Returns:
        Loaded or default :class:`DesktopPrefs` instance.
    """
    path = _prefs_path(cache_dir)
    if not path.is_file():
        return DesktopPrefs()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return DesktopPrefs()
    prefs = DesktopPrefs.from_dict(raw if isinstance(raw, dict) else None)
    # BPM override is strictly per-song and must never stick across launches.
    prefs.settings.bpm = None
    return prefs


def save_prefs(
    prefs: DesktopPrefs,
    cache_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Persist ``prefs`` atomically to ``desktop_prefs.json``.

    Args:
        prefs: Preferences object to save.
        cache_dir: Optional cache directory override.

    Returns:
        Path to the saved JSON file.
    """
    path = _prefs_path(cache_dir)
    desktop_sm.atomic_write_text(path, json.dumps(prefs.to_dict(), indent=2) + "\n")
    return path


class MediaRegistry:
    """Session-scoped whitelist mapping opaque IDs to explicitly approved files."""

    def __init__(self, *, token: str = "") -> None:
        self._lock = threading.Lock()
        self._token = token
        self._id_to_path: dict[str, pathlib.Path] = {}
        self._path_to_id: dict[pathlib.Path, str] = {}

    def set_token(self, token: str) -> None:
        """Bind the server session token appended to returned media URLs."""
        with self._lock:
            self._token = token

    def register(self, file_path: str | pathlib.Path) -> str:
        """Register ``file_path`` and return its opaque ``media_id``.

        Args:
            file_path: Existing local audio or image path.

        Returns:
            Opaque hexadecimal media identifier.

        Raises:
            FileNotFoundError: If ``file_path`` does not exist on disk.
        """
        resolved = pathlib.Path(file_path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Media file not found: {resolved}")
        with self._lock:
            existing = self._path_to_id.get(resolved)
            if existing is not None:
                return existing
            media_id = uuid.uuid4().hex[:16]
            self._id_to_path[media_id] = resolved
            self._path_to_id[resolved] = media_id
            return media_id

    def media_url(self, file_path: str | pathlib.Path) -> str:
        """Register ``file_path`` and return its tokenized, cache-busted ``/api/media/<id>`` URL."""
        media_id = self.register(file_path)
        resolved = pathlib.Path(file_path).resolve()
        st = resolved.stat()
        ver = f"{st.st_mtime_ns}-{st.st_size}"
        with self._lock:
            token = self._token
        if token:
            return f"/api/media/{media_id}?token={token}&v={ver}"
        return f"/api/media/{media_id}?v={ver}"

    def resolve(self, media_id: str) -> pathlib.Path | None:
        """Resolve an approved ``media_id`` to its local path, or ``None``."""
        with self._lock:
            path = self._id_to_path.get(media_id)
        if path is None or not path.is_file():
            return None
        return path

    @staticmethod
    def guess_mime_type(path: pathlib.Path) -> str:
        """Determine MIME content type for a registered media file."""
        ext = path.suffix.lower()
        if ext in _EXTRA_MIME_TYPES:
            return _EXTRA_MIME_TYPES[ext]
        guessed, _ = mimetypes.guess_type(path.name)
        return guessed or "application/octet-stream"


def _save_cover_bytes(
    data: bytes,
    ext: str,
    cache_dir: pathlib.Path,
) -> pathlib.Path:
    """Persist extracted embedded cover art bytes under ``desktop_covers/``."""
    cover_dir = cache_dir / "desktop_covers"
    cover_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()[:16]
    safe_ext = ext if ext.startswith(".") else f".{ext or 'jpg'}"
    dest = cover_dir / f"cover_{digest}{safe_ext}"
    if not dest.is_file():
        dest.write_bytes(data)
    return dest


def inspect_track(
    audio_path: str | pathlib.Path,
    *,
    media_registry: MediaRegistry | None = None,
    cache_dir: pathlib.Path | None = None,
) -> dict[str, typing.Any]:
    """Read audio tags, probe duration/sample rate/channels, and cache cover art.

    Args:
        audio_path: Path to an audio file.
        media_registry: Optional :class:`MediaRegistry` for serving audio/cover URLs.
        cache_dir: Optional cache directory for extracted album art.

    Returns:
        Dictionary of track metadata and registered media URLs.

    Raises:
        FileNotFoundError: If ``audio_path`` does not exist.
    """
    path = pathlib.Path(audio_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if path.suffix.lower() not in desktop_sm.SUPPORTED_AUDIO_EXTENSIONS:
        raise ValueError(f"Unsupported audio file format: {path.suffix or '(none)'}")
    meta = audio_metadata.read_audio_metadata(path)
    duration_sec, sample_rate, channels, fmt = desktop_sm.probe_audio_info(path)
    base_cache = (
        cache_dir if cache_dir is not None else pretrained.get_default_cache_dir()
    )

    audio_media_id = ""
    audio_url = ""
    if media_registry is not None:
        audio_media_id = media_registry.register(path)
        audio_url = media_registry.media_url(path)

    cover_media_id = ""
    cover_url = ""
    if meta.cover_art_bytes and meta.cover_art_ext:
        cover_path = _save_cover_bytes(
            meta.cover_art_bytes, meta.cover_art_ext, base_cache
        )
        if media_registry is not None:
            cover_media_id = media_registry.register(cover_path)
            cover_url = media_registry.media_url(cover_path)

    discovered = _require_sm_media().discover_sibling_media(
        path, probe_image_dimensions=not cover_url
    )
    if not cover_url and media_registry is not None and discovered.jacket is not None:
        try:
            jacket_target = discovered.jacket.resolve()
        except OSError:
            jacket_target = None
        if (
            jacket_target is not None
            and jacket_target.is_file()
            and jacket_target.is_relative_to(path.parent.resolve())
            and jacket_target.suffix.lower() in desktop_sm.SUPPORTED_IMAGE_EXTENSIONS
        ):
            cover_media_id = media_registry.register(jacket_target)
            cover_url = media_registry.media_url(jacket_target)

    return {
        "audio_path": str(path),
        "filename": path.name,
        "title": meta.title or discovered.title or path.stem,
        "subtitle": meta.subtitle or discovered.subtitle,
        "artist": meta.artist or discovered.artist,
        "genre": meta.genre or discovered.genre,
        "format": fmt,
        "duration_sec": round(duration_sec, 3),
        "sample_rate": sample_rate,
        "channels": channels,
        "audio_media_id": audio_media_id,
        "audio_url": audio_url,
        "cover_media_id": cover_media_id,
        "cover_url": cover_url,
    }


class RecentChartsStore:
    """Thread-safe bounded persistence for recently generated charts (max 12)."""

    def __init__(
        self,
        *,
        cache_dir: pathlib.Path | None = None,
        max_items: int = MAX_RECENT_CHARTS,
    ) -> None:
        self._cache_dir = cache_dir
        self._max_items = max_items
        self._lock = threading.Lock()
        self._items: list[dict[str, typing.Any]] = self._load()

    def _load(self) -> list[dict[str, typing.Any]]:
        """Read persisted recent charts from disk safely."""
        path = _recent_path(self._cache_dir)
        if not path.is_file():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        if not isinstance(raw, list):
            return []
        return [dict(item) for item in raw if isinstance(item, dict)][: self._max_items]

    def _save_locked(self) -> None:
        """Persist current list while lock is held (without bloated ``sm_text``)."""
        slim: list[dict[str, typing.Any]] = []
        for item in self._items[: self._max_items]:
            entry = dict(item)
            entry.pop("sm_text", None)
            slim.append(entry)
        desktop_sm.atomic_write_text(
            _recent_path(self._cache_dir), json.dumps(slim, indent=2) + "\n"
        )

    def list(self) -> list[dict[str, typing.Any]]:
        """Return recent chart records ordered newest-first."""
        with self._lock:
            return [dict(item) for item in self._items]

    def get(self, chart_id: str) -> dict[str, typing.Any] | None:
        """Return chart record matching ``chart_id`` or ``None``."""
        with self._lock:
            for item in self._items:
                if item.get("id") == chart_id:
                    return dict(item)
        return None

    @staticmethod
    def entry_exists_on_disk(item: collections.abc.Mapping[str, typing.Any]) -> bool:
        """Return ``True`` when the chart's ``.sm`` and audio files still exist."""
        sm_raw = str(item.get("sm_path") or "").strip()
        if not sm_raw:
            return False
        try:
            if not pathlib.Path(sm_raw).is_file():
                return False
            audio_raw = str(item.get("audio_path") or "").strip()
            if audio_raw and not pathlib.Path(audio_raw).is_file():
                return False
        except (OSError, ValueError):
            return False
        return True

    def pop(self, chart_id: str) -> dict[str, typing.Any] | None:
        """Atomically remove and return ``chart_id`` from persisted recents."""
        with self._lock:
            removed_item: dict[str, typing.Any] | None = None
            kept: list[dict[str, typing.Any]] = []
            for item in self._items:
                if removed_item is None and item.get("id") == chart_id:
                    removed_item = dict(item)
                else:
                    kept.append(item)
            if removed_item is None:
                return None
            self._items = kept
            self._save_locked()
            return removed_item

    def remove(self, chart_id: str) -> bool:
        """Remove ``chart_id`` from persisted recents without deleting files."""
        return self.pop(chart_id) is not None

    def drain(self) -> list[dict[str, typing.Any]]:
        """Atomically clear and return all persisted recents without deleting files."""
        with self._lock:
            if not self._items:
                return []
            drained = [dict(item) for item in self._items]
            self._items = []
            self._save_locked()
            return drained

    def clear(self) -> int:
        """Clear all persisted recents without deleting files on disk."""
        return len(self.drain())

    def prune_missing(self) -> list[str]:
        """Drop persisted recents whose ``.sm`` or audio file is missing on disk."""
        with self._lock:
            kept: list[dict[str, typing.Any]] = []
            removed_ids: list[str] = []
            for item in self._items:
                if self.entry_exists_on_disk(item):
                    kept.append(item)
                else:
                    removed_ids.append(str(item.get("id", "")))
            if removed_ids:
                self._items = kept
                self._save_locked()
            return removed_ids

    def upsert(self, chart: dict[str, typing.Any]) -> list[dict[str, typing.Any]]:
        """Insert or move ``chart`` to the front, returning any evicted items."""
        chart_id = str(chart.get("id", ""))
        sm_path = str(chart.get("sm_path", ""))
        with self._lock:
            filtered = [
                item
                for item in self._items
                if item.get("id") != chart_id
                and (not sm_path or item.get("sm_path") != sm_path)
            ]
            combined = [dict(chart), *filtered]
            self._items = combined[: self._max_items]
            evicted = combined[self._max_items :]
            self._save_locked()
            return evicted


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
    "save_prefs",
    "select_default_preset",
    "summarize_sm_difficulties",
]
