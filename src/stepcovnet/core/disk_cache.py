"""Shared bounded local-SSD disk-cache sizing, LRU pruning, and XDG path helpers."""

from __future__ import annotations

import contextlib
import math
import os
import pathlib
import shutil
import threading
import time
import warnings
from collections.abc import Iterable

BEAT_MERT_CACHE_MAX_GIB_ENV_VAR = "STEPCOVNET_BEAT_MERT_CACHE_MAX_GIB"
DEFAULT_BEAT_MERT_CACHE_MAX_GIB = 32.0

VAL_BEAT_MERT_CACHE_MAX_GIB_ENV_VAR = "STEPCOVNET_VAL_BEAT_MERT_CACHE_MAX_GIB"
DEFAULT_VAL_BEAT_MERT_CACHE_MAX_GIB = 24.0

AUX_CACHE_MAX_GIB_ENV_VAR = "STEPCOVNET_AUX_CACHE_MAX_GIB"
DEFAULT_AUX_CACHE_MAX_GIB = 48.0

DEFAULT_PRUNE_MIN_AGE_SECONDS = 300.0
DEFAULT_HIT_TOUCH_INTERVAL_SECONDS = 3600.0
DEFAULT_TRACKER_REFRESH_SECONDS = 60.0

_TRACKER_LOCK = threading.Lock()
_DIR_SIZE_TRACKER: dict[tuple[str, tuple[str, ...]], tuple[int, float]] = {}


def resolve_xdg_cache_dir(*parts: str) -> pathlib.Path:
    """Return a cache directory under ``XDG_CACHE_HOME`` or ``~/.cache``.

    Args:
        *parts: Subdirectory components joined beneath the cache root.

    Returns:
        Resolved cache directory path.
    """
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    cache_root = (
        pathlib.Path(xdg).expanduser() if xdg else (pathlib.Path.home() / ".cache")
    )
    return cache_root.joinpath(*parts)


def resolve_cache_max_bytes(env_var: str, default_gib: float) -> int:
    """Return bounded disk-cache cap in bytes from ``env_var`` or ``default_gib``.

    Args:
        env_var: Environment variable name specifying a GiB cap.
        default_gib: Fallback cap in GiB when ``env_var`` is unset or invalid.

    Returns:
        Positive cache budget in bytes.
    """
    raw = os.environ.get(env_var)
    if raw is not None:
        stripped = raw.strip()
        if stripped:
            try:
                gib = float(stripped)
            except ValueError:
                gib = float("nan")
            if math.isfinite(gib) and gib > 0.0:
                return max(1, int(gib * float(1024**3)))
            warnings.warn(
                f"Ignoring invalid {env_var}={raw!r}; "
                f"using default {float(default_gib):.1f} GiB.",
                UserWarning,
                stacklevel=2,
            )
    return max(1, int(float(default_gib) * float(1024**3)))


def touch_cache_hit(
    path: pathlib.Path,
    *,
    min_interval_seconds: float = DEFAULT_HIT_TOUCH_INTERVAL_SECONDS,
) -> bool:
    """Refresh ``path`` mtime on cache hit when older than ``min_interval_seconds``.

    Throttling mtime updates avoids hot-loop metadata write amplification while
    keeping actively used cache files newest for LRU pruning.

    Args:
        path: Existing cached file path.
        min_interval_seconds: Minimum elapsed seconds since mtime before touching.

    Returns:
        ``True`` if ``os.utime`` updated ``path``; ``False`` otherwise.
    """
    try:
        st = path.stat()
    except OSError:
        return False
    now = time.time()
    if (now - st.st_mtime) < max(0.0, float(min_interval_seconds)):
        return False
    try:
        os.utime(path, (now, now))
        return True
    except OSError:
        return False


def _safe_resolve_str(path: pathlib.Path) -> str:
    """Resolve ``path`` to a normalized string, falling back cleanly on OS/loop errors."""
    try:
        return str(path.resolve(strict=False))
    except (OSError, RuntimeError):
        if path.is_absolute():
            return os.path.normpath(os.fspath(path))
        return os.path.normpath(str(pathlib.Path.cwd() / path))


def _tracker_key(
    cache_dir: pathlib.Path, suffixes: tuple[str, ...]
) -> tuple[str, tuple[str, ...]]:
    """Return normalized in-process tracker key for ``(cache_dir, suffixes)``."""
    return (_safe_resolve_str(cache_dir), tuple(suffixes))


def _scan_cache_entries(
    cache_dir: pathlib.Path,
    *,
    suffixes: tuple[str, ...],
) -> tuple[int, list[tuple[float, int, pathlib.Path]]]:
    """Scan ``cache_dir`` once and return ``(total_bytes, [(mtime, size, path)])``."""
    total_bytes = 0
    entries: list[tuple[float, int, pathlib.Path]] = []
    try:
        with os.scandir(cache_dir) as it:
            for entry in it:
                name = entry.name
                if name.startswith(".") or not name.endswith(suffixes):
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if not entry.is_file(follow_symlinks=False):
                    continue
                size = int(st.st_size)
                total_bytes += size
                entries.append((float(st.st_mtime), size, pathlib.Path(entry.path)))
    except OSError:
        return 0, []
    return total_bytes, entries


def measure_dir_bytes(
    cache_dir: pathlib.Path,
    *,
    suffixes: tuple[str, ...] = (".npy", ".npz"),
) -> int:
    """Return total byte size of matching cache files in ``cache_dir`` and cache it.

    Args:
        cache_dir: Directory containing cached artifacts.
        suffixes: Allowed filename suffixes to include in the total.

    Returns:
        Total size in bytes across matching non-hidden files.
    """
    total_bytes, _ = _scan_cache_entries(cache_dir, suffixes=suffixes)
    key = _tracker_key(cache_dir, suffixes)
    with _TRACKER_LOCK:
        _DIR_SIZE_TRACKER[key] = (total_bytes, time.monotonic())
    return total_bytes


def enforce_disk_cache_budget(
    cache_dir: pathlib.Path,
    *,
    max_bytes: int,
    suffixes: tuple[str, ...] = (".npy", ".npz"),
    min_age_seconds: float = DEFAULT_PRUNE_MIN_AGE_SECONDS,
    protected_filenames: Iterable[str | os.PathLike[str]] = (),
    max_evict: int | None = None,
) -> tuple[int, int]:
    """Evict oldest stale cache files in ``cache_dir`` until size ``<= max_bytes``.

    Never deletes files modified within ``min_age_seconds`` or listed in
    ``protected_filenames`` so concurrent sessions and open mmaps stay safe.

    Args:
        cache_dir: Cache directory to prune.
        max_bytes: Target maximum total bytes for matching files.
        suffixes: Allowed filename suffixes managed by this cache.
        min_age_seconds: Minimum age in seconds before a file is eligible.
        protected_filenames: Paths excluded from eviction.
        max_evict: Optional cap on files unlinked in a single call.

    Returns:
        Tuple ``(evicted_count, freed_bytes)``.
    """
    try:
        if not cache_dir.is_dir():
            return 0, 0
    except OSError:
        return 0, 0
    budget = max(0, int(max_bytes))
    total_bytes, entries = _scan_cache_entries(cache_dir, suffixes=suffixes)
    key = _tracker_key(cache_dir, suffixes)
    if total_bytes <= budget:
        with _TRACKER_LOCK:
            _DIR_SIZE_TRACKER[key] = (total_bytes, time.monotonic())
        return 0, 0

    protected = {
        _safe_resolve_str(pathlib.Path(os.fspath(p))) for p in protected_filenames
    }
    cutoff = time.time() - max(0.0, float(min_age_seconds))
    candidates = [
        (mtime, size, path)
        for mtime, size, path in entries
        if mtime <= cutoff and _safe_resolve_str(path) not in protected
    ]
    candidates.sort(key=lambda item: item[0])
    limit = len(candidates) if max_evict is None else max(0, int(max_evict))

    evicted = 0
    freed = 0
    for _, size, path in candidates[:limit]:
        if total_bytes <= budget:
            break
        try:
            path.unlink()
        except FileNotFoundError:
            total_bytes = max(0, total_bytes - size)
            continue
        except OSError:
            continue
        evicted += 1
        freed += size
        total_bytes = max(0, total_bytes - size)

    with _TRACKER_LOCK:
        _DIR_SIZE_TRACKER[key] = (total_bytes, time.monotonic())
    return evicted, freed


def can_write_to_cache(
    cache_dir: pathlib.Path,
    needed_bytes: int,
    *,
    min_free_bytes: int,
    max_bytes: int | None = None,
    suffixes: tuple[str, ...] = (".npy", ".npz"),
    refresh_seconds: float = DEFAULT_TRACKER_REFRESH_SECONDS,
    free_bytes: int | None = None,
) -> bool:
    """Return True if writing ``needed_bytes`` satisfies both disk-free and size caps.

    Uses an in-process directory-size tracker refreshed at most once every
    ``refresh_seconds`` so hot per-song loops remain O(1) without directory scans.

    Args:
        cache_dir: Target cache directory (must exist).
        needed_bytes: Incoming payload size in bytes.
        min_free_bytes: Minimum filesystem free-space floor in bytes.
        max_bytes: Optional maximum total cache directory size in bytes.
        suffixes: Filename suffixes counted toward ``max_bytes``.
        refresh_seconds: Tracker TTL before rescanning ``cache_dir``.
        free_bytes: Optional pre-queried free bytes to avoid duplicate
            ``shutil.disk_usage`` calls.

    Returns:
        ``True`` when the write fits within free-space and cache-size bounds.
    """
    incoming = max(0, int(needed_bytes))
    if free_bytes is None:
        try:
            avail_free = int(shutil.disk_usage(cache_dir).free)
        except OSError:
            return False
    else:
        avail_free = int(free_bytes)
    if avail_free < int(min_free_bytes) + incoming:
        return False
    if max_bytes is None:
        return True
    cap = max(0, int(max_bytes))
    if incoming > cap:
        return False
    key = _tracker_key(cache_dir, suffixes)
    now = time.monotonic()
    tracked_bytes: int | None = None
    with _TRACKER_LOCK:
        entry = _DIR_SIZE_TRACKER.get(key)
        if entry is not None and (now - entry[1]) <= max(0.0, float(refresh_seconds)):
            tracked_bytes = entry[0]
    if tracked_bytes is None:
        tracked_bytes = measure_dir_bytes(cache_dir, suffixes=suffixes)
    return (tracked_bytes + incoming) <= cap


def record_cache_write(
    cache_dir: pathlib.Path,
    written_bytes: int,
    *,
    suffixes: tuple[str, ...] = (".npy", ".npz"),
) -> None:
    """Add ``written_bytes`` to the tracked size for ``cache_dir``.

    Args:
        cache_dir: Cache directory where a file was just persisted.
        written_bytes: Number of bytes written.
        suffixes: Suffix tuple matching the tracker key.
    """
    delta = max(0, int(written_bytes))
    if delta == 0:
        return
    key = _tracker_key(cache_dir, suffixes)
    with _TRACKER_LOCK:
        entry = _DIR_SIZE_TRACKER.get(key)
        if entry is not None:
            _DIR_SIZE_TRACKER[key] = (entry[0] + delta, entry[1])


def reset_dir_size_tracker() -> None:
    """Clear the in-process directory-size tracker (intended for unit tests)."""
    with _TRACKER_LOCK:
        _DIR_SIZE_TRACKER.clear()


def safe_file_size(path: pathlib.Path) -> int:
    """Return file size in bytes for ``path``, or ``0`` if unreadable."""
    with contextlib.suppress(OSError):
        return int(path.stat().st_size)
    return 0


__all__ = [
    "AUX_CACHE_MAX_GIB_ENV_VAR",
    "BEAT_MERT_CACHE_MAX_GIB_ENV_VAR",
    "DEFAULT_AUX_CACHE_MAX_GIB",
    "DEFAULT_BEAT_MERT_CACHE_MAX_GIB",
    "DEFAULT_HIT_TOUCH_INTERVAL_SECONDS",
    "DEFAULT_PRUNE_MIN_AGE_SECONDS",
    "DEFAULT_TRACKER_REFRESH_SECONDS",
    "DEFAULT_VAL_BEAT_MERT_CACHE_MAX_GIB",
    "VAL_BEAT_MERT_CACHE_MAX_GIB_ENV_VAR",
    "can_write_to_cache",
    "enforce_disk_cache_budget",
    "measure_dir_bytes",
    "record_cache_write",
    "reset_dir_size_tracker",
    "resolve_cache_max_bytes",
    "resolve_xdg_cache_dir",
    "safe_file_size",
    "touch_cache_hit",
]
