"""Desktop Studio media whitelist, track probe, and persisted recent charts."""

from __future__ import annotations

import collections.abc
import contextlib
import hashlib
import importlib
import json
import mimetypes
import os
import pathlib
import tempfile
import threading
import typing
import uuid

from stepcovnet.core import audio_metadata, pretrained
from stepcovnet.desktop import sm as desktop_sm

MAX_RECENT_CHARTS = 12
RECENT_FILENAME = "recent_charts.json"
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


def require_sm_media() -> typing.Any:
    """Return ``stepcovnet.generator.media`` lazily on first track inspection."""
    existing = globals().get("sm_media")
    if existing is not None:
        return existing
    mod = importlib.import_module("stepcovnet.generator.media")
    globals()["sm_media"] = mod
    return mod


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
        try:
            resolved = pathlib.Path(file_path).resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise FileNotFoundError(f"Media file not found: {file_path}") from exc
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
        with self._lock:
            resolved = self._id_to_path[media_id]
            token = self._token
        st = resolved.stat()
        ver = f"{st.st_mtime_ns}-{st.st_size}"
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


def _normalize_cover_ext(ext: str) -> str:
    """Return a validated, lowercased image extension from the allowlist."""
    raw = ext.strip().lower()
    candidate = raw if raw.startswith(".") else f".{raw}"
    return candidate if candidate in desktop_sm.SUPPORTED_IMAGE_EXTENSIONS else ".jpg"


def _atomic_write_bytes(dest_path: pathlib.Path, content: bytes) -> None:
    """Write ``content`` to ``dest_path`` atomically via a same-directory temp file."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest_path.parent,
            prefix=f".{dest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_f:
            tmp_path = pathlib.Path(tmp_f.name)
            tmp_f.write(content)
            tmp_f.flush()
            os.fsync(tmp_f.fileno())
        tmp_path.replace(dest_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _save_cover_bytes(
    data: bytes,
    ext: str,
    cache_dir: pathlib.Path,
) -> pathlib.Path:
    """Persist extracted embedded cover art bytes under ``desktop_covers/``."""
    cover_dir = cache_dir / "desktop_covers"
    cover_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()[:16]
    safe_ext = _normalize_cover_ext(ext)
    dest = cover_dir / f"cover_{digest}{safe_ext}"
    with contextlib.suppress(OSError):
        if (
            not dest.is_symlink()
            and dest.is_file()
            and dest.stat().st_size == len(data)
        ):
            return dest
    _atomic_write_bytes(dest, data)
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
        ValueError: If ``audio_path`` has an unsupported audio extension.
    """
    try:
        path = pathlib.Path(audio_path).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise FileNotFoundError(f"Audio file not found: {audio_path}") from exc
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

    discovered = require_sm_media().discover_sibling_media(
        path, probe_image_dimensions=not cover_url
    )
    if not cover_url and media_registry is not None and discovered.jacket is not None:
        try:
            jacket_target = discovered.jacket.resolve(strict=True)
        except (OSError, RuntimeError):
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


def _recent_path(cache_dir: pathlib.Path | None = None) -> pathlib.Path:
    """Return path to ``recent_charts.json``."""
    base = cache_dir if cache_dir is not None else pretrained.get_default_cache_dir()
    return base / RECENT_FILENAME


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


__all__ = [
    "MAX_RECENT_CHARTS",
    "MediaRegistry",
    "RECENT_FILENAME",
    "RecentChartsStore",
    "inspect_track",
    "require_sm_media",
]
