"""Dataset split discovery, chart container, and lazy MERT/transient caching for DDCL."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import math
import mmap
import os
import pathlib
import re
import shutil
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

import numpy as np

from stepcovnet import runtime
from stepcovnet.core import disk_cache
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.slot48 import constants, features
from stepcovnet.slot48 import dataset_config as config
from stepcovnet.slot48 import placement_common as pc
from stepcovnet.ssl import cache as ssl_cache


def resolve_facade_hook(name: str, default: Any, *aliases: str) -> Any:
    """Resolve ``name`` (or legacy ``aliases``) on ``stepcovnet.slot48.datasets``."""
    return runtime.facade.resolve_facade_hook(
        "stepcovnet.slot48.datasets", name, default, *aliases
    )


def _advise_file(
    path: str | os.PathLike[str] | pathlib.Path,
    advice_name: str,
) -> bool:
    """Apply ``os.posix_fadvise`` (by constant name) to ``path`` if supported."""
    fadvise = getattr(os, "posix_fadvise", None)
    advice = getattr(os, advice_name, None)
    if fadvise is None or advice is None:
        return False
    try:
        fd = os.open(os.fspath(path), os.O_RDONLY)
    except OSError:
        return False
    try:
        fadvise(fd, 0, 0, int(advice))
        return True
    except (OSError, ValueError):
        return False
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)


def advise_file_willneed(path: str | os.PathLike[str] | pathlib.Path) -> bool:
    """Advise the OS kernel to readahead ``path`` asynchronously.

    Args:
        path: File path to hint via ``POSIX_FADV_WILLNEED``.

    Returns:
        True if ``posix_fadvise`` succeeded, else False.
    """
    return _advise_file(path, "POSIX_FADV_WILLNEED")


def advise_file_dontneed(path: str | os.PathLike[str] | pathlib.Path) -> bool:
    """Advise the OS kernel to drop clean page-cache pages for ``path``.

    Args:
        path: File path to release via ``POSIX_FADV_DONTNEED``.

    Returns:
        True if ``posix_fadvise`` succeeded, else False.
    """
    return _advise_file(path, "POSIX_FADV_DONTNEED")


def warm_mmap_array(arr: np.ndarray) -> None:
    """Prefetch OS pages for a read-only ``np.memmap`` slice without allocating copies.

    Args:
        arr: Cached NumPy array (no-op for non-memmap or empty arrays).
    """
    if not isinstance(arr, np.memmap) or arr.size == 0:
        return
    filename = getattr(arr, "filename", None)
    if filename:
        advise_file_willneed(filename)
    mmap_obj = getattr(arr, "_mmap", None)
    madv_willneed = getattr(mmap, "MADV_WILLNEED", None)
    if (
        mmap_obj is not None
        and madv_willneed is not None
        and hasattr(mmap_obj, "madvise")
    ):
        with contextlib.suppress(OSError, ValueError):
            mmap_obj.madvise(int(madv_willneed))
    if arr.flags.c_contiguous:
        with contextlib.suppress(ValueError, TypeError):
            _ = int(arr.view(np.uint8).reshape(-1)[::4096].sum())


def _array_anon_bytes(arr: np.ndarray) -> int:
    """Return anonymous RAM byte count (``0`` for file-backed ``np.memmap``)."""
    return 0 if isinstance(arr, np.memmap) else int(arr.nbytes)


class LazyMertBeatCache(ssl_cache.BoundedArrayLruCache):
    """Thread-safe bounded LRU cache with single-flight loading and POSIX eviction.

    Attributes:
        max_songs: Maximum number of songs retained in the LRU cache.
        max_bytes: Optional anonymous-RAM byte cap across retained entries.
        min_avail_ram_bytes: Optional host ``MemAvailable`` floor triggering eviction.
    """

    def __init__(
        self,
        max_songs: int,
        *,
        max_bytes: int | None = None,
        max_anon_songs: int | None = None,
        max_anon_bytes: int | None = None,
        min_avail_ram_bytes: int | None = None,
    ) -> None:
        super().__init__(max_songs)
        self._max_bytes = int(max_bytes) if max_bytes is not None else None
        self._max_anon_songs = (
            max(1, int(max_anon_songs)) if max_anon_songs is not None else None
        )
        self._max_anon_bytes = (
            max(0, int(max_anon_bytes)) if max_anon_bytes is not None else None
        )
        self._min_avail_ram_bytes = (
            int(min_avail_ram_bytes)
            if min_avail_ram_bytes is not None and int(min_avail_ram_bytes) > 0
            else None
        )
        self._cached_bytes = 0
        self._reserved_anon_bytes = 0
        self._thread_reserved: dict[int, list[int]] = {}
        self._inflight: dict[str, threading.Event] = {}

    @property
    def max_songs(self) -> int:
        """Return the maximum number of songs retained in the LRU cache."""
        return self._max_songs

    @property
    def cached_bytes(self) -> int:
        """Return total anonymous-RAM bytes currently held by cached entries."""
        with self._lock:
            return self._cached_bytes

    def clear(self) -> None:
        """Drop all resident song arrays from the LRU cache."""
        with self._lock:
            self._cache.clear()
            self._cached_bytes = 0

    @property
    def anon_bytes(self) -> int:
        """Return total bytes held by non-``np.memmap`` anonymous RAM entries."""
        with self._lock:
            return sum(
                int(arr.nbytes)
                for arr in self._cache.values()
                if not isinstance(arr, np.memmap)
            )

    def _current_anon_bytes_locked(self) -> int:
        return sum(
            int(arr.nbytes)
            for arr in self._cache.values()
            if not isinstance(arr, np.memmap)
        )

    def _read_avail_ram_bytes(self) -> int | None:
        """Read OS ``MemAvailable`` in bytes outside ``self._lock``."""
        if self._min_avail_ram_bytes is None:
            return None
        avail_gib = resolve_facade_hook(
            "read_available_ram_gib", read_available_ram_gib
        )()
        if avail_gib is None or not math.isfinite(avail_gib) or avail_gib < 0.0:
            return None
        return int(avail_gib * float(1024**3))

    def _has_avail_ram_headroom_locked(
        self,
        add_bytes: int,
        avail_bytes: int | None,
        *,
        already_allocated: bool = False,
    ) -> bool:
        if self._min_avail_ram_bytes is None or avail_bytes is None:
            return True
        extra = 0 if already_allocated else add_bytes
        return (
            avail_bytes - (self._reserved_anon_bytes + extra)
            >= self._min_avail_ram_bytes
        )

    def _pop_thread_reservations_above_locked(self, tid: int, depth: int) -> int:
        stack = self._thread_reserved.get(tid)
        if not stack or len(stack) <= depth:
            return 0
        released = 0
        while len(stack) > depth:
            released += stack.pop()
        if not stack:
            self._thread_reserved.pop(tid, None)
        if released > 0:
            self._reserved_anon_bytes = max(0, self._reserved_anon_bytes - released)
        return released

    def can_keep_anon_bytes(
        self, nbytes: int, *, already_allocated: bool = False
    ) -> bool:
        """Return True if adding an anonymous array of ``nbytes`` fits the byte budget."""
        if self._max_anon_bytes is None and self._min_avail_ram_bytes is None:
            return True
        size = int(nbytes)
        if size <= 0:
            return False
        avail_bytes = self._read_avail_ram_bytes()
        with self._lock:
            if (
                self._max_anon_bytes is not None
                and self._current_anon_bytes_locked() + self._reserved_anon_bytes + size
                > self._max_anon_bytes
            ):
                return False
            return self._has_avail_ram_headroom_locked(
                size, avail_bytes, already_allocated=already_allocated
            )

    def try_reserve_anon_bytes(
        self, nbytes: int, *, already_allocated: bool = False
    ) -> bool:
        """Atomically reserve ``nbytes`` for the calling thread until ``get_or_load`` commits.

        The reservation is released inside ``get_or_load`` under the same
        ``self._lock`` acquisition that inserts the loaded array into
        ``self._cache`` (or in ``finally:`` on failure), closing the TOCTOU gap
        between cold-load check and cache insertion. Concurrent cold loads may
        be slightly conservative near ``min_avail_ram_bytes`` while OS pages
        fault in; pass ``already_allocated=True`` when pinning an array already
        present in anonymous RAM so ``MemAvailable`` is not double-subtracted.
        """
        if self._max_anon_bytes is None and self._min_avail_ram_bytes is None:
            return True
        size = int(nbytes)
        if size <= 0:
            return False
        tid = threading.get_ident()
        avail_bytes = self._read_avail_ram_bytes()
        with self._lock:
            if (
                self._max_anon_bytes is not None
                and self._current_anon_bytes_locked() + self._reserved_anon_bytes + size
                > self._max_anon_bytes
            ):
                return False
            if not self._has_avail_ram_headroom_locked(
                size, avail_bytes, already_allocated=already_allocated
            ):
                return False
            self._reserved_anon_bytes += size
            self._thread_reserved.setdefault(tid, []).append(size)
            return True

    def release_thread_anon_reservation(self) -> None:
        """Release the most recent uncommitted anonymous-byte reservation on this thread."""
        tid = threading.get_ident()
        with self._lock:
            stack = self._thread_reserved.get(tid)
            if stack:
                held = stack.pop()
                if not stack:
                    self._thread_reserved.pop(tid, None)
                if held > 0:
                    self._reserved_anon_bytes = max(0, self._reserved_anon_bytes - held)

    @contextlib.contextmanager
    def reserve_anon_bytes(
        self, nbytes: int, *, already_allocated: bool = False
    ) -> Iterator[bool]:
        """Context-managed wrapper around :meth:`try_reserve_anon_bytes`."""
        reserved = self.try_reserve_anon_bytes(
            nbytes, already_allocated=already_allocated
        )
        try:
            yield reserved
        finally:
            if reserved:
                self.release_thread_anon_reservation()

    def contains(self, song_key: str) -> bool:
        """Return True if ``song_key`` is currently resident in the cache."""
        with self._lock:
            return song_key in self._cache

    def active_filenames(self) -> frozenset[str]:
        """Return resolved filenames of currently cached file-backed ``np.memmap`` arrays."""
        with self._lock:
            out: set[str] = set()
            for arr in self._cache.values():
                filename = getattr(arr, "filename", None)
                if isinstance(arr, np.memmap) and filename:
                    out.add(str(pathlib.Path(str(filename)).resolve()))
            return frozenset(out)

    def prioritize_keys(self, keys: Iterable[str]) -> None:
        """Move still-needed keys to the MRU end so LRU evicts dead keys first.

        Args:
            keys: Cache keys that should remain resident before upcoming loads.
        """
        with self._lock:
            for key in keys:
                if key in self._cache:
                    self._cache.move_to_end(key)

    def get_or_load(
        self,
        song_key: str,
        loader: Callable[[], np.ndarray],
    ) -> np.ndarray:
        """Return cached read-only array for ``song_key`` or load and cache it.

        Deduplicates concurrent cold loads for the same ``song_key`` and issues
        ``POSIX_FADV_DONTNEED`` when evicted entries are file-backed ``np.memmap``
        arrays.

        Args:
            song_key: Unique song key in the LRU cache.
            loader: Zero-arg callable producing the full-song array on miss.

        Returns:
            Read-only NumPy array (or ``np.memmap``) for ``song_key``.
        """
        while True:
            wait_ev: threading.Event | None = None
            with self._lock:
                cached = self._cache.get(song_key)
                if cached is not None:
                    self._cache.move_to_end(song_key)
                    return cached
                wait_ev = self._inflight.get(song_key)
                if wait_ev is None:
                    own_ev = threading.Event()
                    self._inflight[song_key] = own_ev
                    break
            wait_ev.wait()

        evicted_mmap_paths: list[str] = []
        tid = threading.get_ident()
        with self._lock:
            depth_before = len(self._thread_reserved.get(tid, ()))
        try:
            loaded = loader()
            loaded.setflags(write=False)
            is_anon = not isinstance(loaded, np.memmap)
            avail_bytes = self._read_avail_ram_bytes() if is_anon else None
            with self._lock:
                held = self._pop_thread_reservations_above_locked(tid, depth_before)
                had_reservation = held > 0
                if is_anon:
                    loaded_bytes = int(loaded.nbytes)
                    if self._max_anon_bytes is not None and (
                        self._max_anon_bytes == 0
                        or loaded_bytes
                        > max(0, self._max_anon_bytes - self._reserved_anon_bytes)
                    ):
                        return loaded
                    if not had_reservation and not self._has_avail_ram_headroom_locked(
                        loaded_bytes, avail_bytes, already_allocated=True
                    ):
                        return loaded
                self._cache[song_key] = loaded
                self._cached_bytes += _array_anon_bytes(loaded)
                while len(self._cache) > self._max_songs:
                    _, ev_arr = self._cache.popitem(last=False)
                    self._cached_bytes -= _array_anon_bytes(ev_arr)
                    ev_filename = getattr(ev_arr, "filename", None)
                    if isinstance(ev_arr, np.memmap) and ev_filename:
                        evicted_mmap_paths.append(str(ev_filename))
                    del ev_arr
                if self._max_bytes is not None:
                    while len(self._cache) > 1 and self._cached_bytes > self._max_bytes:
                        _, ev_arr = self._cache.popitem(last=False)
                        self._cached_bytes -= _array_anon_bytes(ev_arr)
                        ev_filename = getattr(ev_arr, "filename", None)
                        if isinstance(ev_arr, np.memmap) and ev_filename:
                            evicted_mmap_paths.append(str(ev_filename))
                        del ev_arr
                if self._max_anon_songs is not None and is_anon:
                    anon_keys = [
                        k
                        for k, arr in self._cache.items()
                        if not isinstance(arr, np.memmap)
                    ]
                    overflow = len(anon_keys) - self._max_anon_songs
                    for k in anon_keys[: max(0, overflow)]:
                        ev_arr = self._cache.pop(k)
                        self._cached_bytes -= _array_anon_bytes(ev_arr)
                        del ev_arr
                if self._max_anon_bytes is not None and is_anon:
                    anon_items = [
                        (k, int(arr.nbytes))
                        for k, arr in self._cache.items()
                        if not isinstance(arr, np.memmap)
                    ]
                    anon_total = sum(sz for _, sz in anon_items)
                    anon_limit = max(
                        0, self._max_anon_bytes - self._reserved_anon_bytes
                    )
                    idx = 0
                    while anon_total > anon_limit and idx < len(anon_items):
                        ev_k, ev_sz = anon_items[idx]
                        idx += 1
                        ev_arr = self._cache.pop(ev_k)
                        self._cached_bytes -= _array_anon_bytes(ev_arr)
                        del ev_arr
                        anon_total -= ev_sz
                if self._min_avail_ram_bytes is not None:
                    while len(self._cache) > 1:
                        avail = resolve_facade_hook(
                            "read_available_ram_bytes",
                            read_available_ram_bytes,
                        )()
                        if avail is None or avail >= self._min_avail_ram_bytes:
                            break
                        _, ev_arr = self._cache.popitem(last=False)
                        self._cached_bytes -= _array_anon_bytes(ev_arr)
                        ev_filename = getattr(ev_arr, "filename", None)
                        if isinstance(ev_arr, np.memmap) and ev_filename:
                            evicted_mmap_paths.append(str(ev_filename))
                        del ev_arr
                return loaded
        finally:
            with self._lock:
                self._pop_thread_reservations_above_locked(tid, depth_before)
                self._inflight.pop(song_key, None)
            own_ev.set()
            for ev_filename in evicted_mmap_paths:
                advise_file_dontneed(ev_filename)


def extract_lazy_chart_meta(
    chart: Any,
) -> tuple[
    LazyMertBeatCache | None, str, pathlib.Path | None, tuple[pathlib.Path, ...]
]:
    """Extract lazy cache, song key, SSD cache path, and source paths without loading.

    Args:
        chart: ``DdclChart`` instance (eager or lazy).

    Returns:
        Tuple ``(cache, song_key, ssd_path, source_paths)``.
    """
    cache: LazyMertBeatCache | None = None
    song_key = str(getattr(chart, "song_key", ""))
    ssd_path: pathlib.Path | None = None
    source_paths: tuple[pathlib.Path, ...] = ()
    try:
        loader = object.__getattribute__(chart, "_beat_audio_loader")
    except AttributeError:
        loader = None
    candidates: list[Any] = []
    if loader is not None:
        candidates.append(loader)
        defaults = getattr(loader, "__defaults__", None)
        if defaults:
            candidates.extend(defaults)
    for cand in candidates:
        if any(
            hasattr(cand, attr)
            for attr in ("_lazy_cache", "_lazy_ssd_path", "_lazy_song_key")
        ):
            cache = getattr(cand, "_lazy_cache", None)
            song_key = str(getattr(cand, "_lazy_song_key", song_key))
            ssd_path = getattr(cand, "_lazy_ssd_path", None)
            source_paths = tuple(getattr(cand, "_lazy_source_paths", ()) or ())
            break
    if ssd_path is None:
        try:
            raw_audio = object.__getattribute__(chart, "beat_audio")
        except AttributeError:
            raw_audio = None
        raw_filename = getattr(raw_audio, "filename", None)
        if isinstance(raw_audio, np.memmap) and raw_filename:
            ssd_path = pathlib.Path(raw_filename)
    return cache, song_key, ssd_path, source_paths


def is_lazy_transient_chart(chart: Any) -> bool:
    """Return True when ``chart`` defers ``transient_features`` loading via a loader."""
    try:
        loader = object.__getattribute__(chart, "_transient_loader")
        raw_tr = object.__getattribute__(chart, "transient_features")
    except AttributeError:
        return False
    return loader is not None and isinstance(raw_tr, np.ndarray) and raw_tr.size == 0


def extract_lazy_transient_meta(
    chart: Any,
) -> tuple[LazyMertBeatCache | None, str, tuple[pathlib.Path, ...]]:
    """Extract lazy cache, song key, and source paths for transient sidecars without loading."""
    cache: LazyMertBeatCache | None = None
    song_key = str(getattr(chart, "song_key", ""))
    source_paths: tuple[pathlib.Path, ...] = ()
    try:
        loader = object.__getattribute__(chart, "_transient_loader")
    except AttributeError:
        loader = None
    candidates: list[Any] = []
    if loader is not None:
        candidates.append(loader)
        defaults = getattr(loader, "__defaults__", None)
        if defaults:
            candidates.extend(defaults)
    for cand in candidates:
        if any(
            hasattr(cand, attr)
            for attr in ("_lazy_cache", "_lazy_song_key", "_lazy_source_paths")
        ):
            cache = getattr(cand, "_lazy_cache", None)
            song_key = str(getattr(cand, "_lazy_song_key", song_key))
            source_paths = tuple(getattr(cand, "_lazy_source_paths", ()) or ())
            break
    return cache, song_key, source_paths


def advise_charts_dontneed(charts: Sequence[Any]) -> int:
    """Release Linux page-cache pages for all file-backed arrays in ``charts``.

    Args:
        charts: Charts whose SSD/raw SSL files can be dropped from page cache.

    Returns:
        Number of unique file paths for which ``POSIX_FADV_DONTNEED`` succeeded.
    """
    seen: set[pathlib.Path] = set()
    advised = 0
    for chart in charts:
        _, _, ssd_path, source_paths = extract_lazy_chart_meta(chart)
        for path in (ssd_path, *source_paths):
            if path is None or path in seen:
                continue
            seen.add(path)
            if advise_file_dontneed(path):
                advised += 1
    return advised


@dataclasses.dataclass
class DdclChart:
    """One standard-difficulty chart on the 48-slot beat grid.

    Stores per-beat tensors only. Causal ``memlen+1`` windows are built on
    demand so a full Dataset A split fits in WSL RAM.

    Attributes:
        song_key: ``bundle/id`` identifier.
        difficulty: Lowercase DDR difficulty label.
        meter: Chart ``#METER``.
        beat_audio: Z-scored per-beat log-mel ``(n_beats, 32, 80, 3)`` or
            beat-aligned MERT embeddings ``(n_beats, n_frames, feature_dim)``.
        stream: Per-beat ``[meter, bpm]`` ``(n_beats, 2)``.
        slots: Binary ``M-slot48`` targets ``(n_beats, 48)``.
        memlen: Context beats besides the current one (paper: 15).
        offset_sec: Simfile ``#OFFSET`` for decoding slot centers to seconds.
        bpm_segments: BPM ladder aligned with ``slots``.
        gt_times_sec: Chart onset times in seconds, sorted.
        beat_activations: Optional beat-aligned Beat This! frame activations
            ``(n_beats, n_frames, 2)``.
    """

    song_key: str
    difficulty: str
    meter: int
    beat_audio: np.ndarray
    stream: np.ndarray
    slots: np.ndarray
    memlen: int
    offset_sec: float = 0.0
    bpm_segments: tuple[prep_models.BpmSegment, ...] = ()
    timing_segments: tuple[prep_models.TimingSegment, ...] = ()
    gt_times_sec: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )
    beat_activations: np.ndarray | None = None
    transient_features: np.ndarray | None = None
    struct_bar: np.ndarray | None = None
    hold_start_slots: np.ndarray | None = None
    hold_end_slots: np.ndarray | None = None
    active_hold_slots: np.ndarray | None = None
    jump_slots: np.ndarray | None = None
    hold_dur_slots: np.ndarray | None = None
    source_name: str = ""
    _beat_audio_loader: Callable[[], np.ndarray] | None = dataclasses.field(
        default=None,
        repr=False,
        compare=False,
    )
    _transient_loader: Callable[[], np.ndarray] | None = dataclasses.field(
        default=None,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        """Clear copied ``_transient_loader`` when explicit ``None`` or data is given."""
        raw_tr = object.__getattribute__(self, "transient_features")
        if raw_tr is None or raw_tr.size > 0:
            object.__setattr__(self, "_transient_loader", None)

    def __setattr__(self, name: str, value: Any) -> None:
        """Clear ``_transient_loader`` whenever ``transient_features`` is overwritten."""
        object.__setattr__(self, name, value)
        if name == "transient_features":
            object.__setattr__(self, "_transient_loader", None)

    @property
    def has_transient_features(self) -> bool:
        """Return True when transient features exist (eager or lazy) without loading."""
        raw_tr = object.__getattribute__(self, "transient_features")
        if raw_tr is None:
            return False
        if raw_tr.size > 0:
            return True
        return object.__getattribute__(self, "_transient_loader") is not None

    @property
    def effective_timing_segments(
        self,
    ) -> tuple[prep_models.TimingSegment | prep_models.BpmSegment, ...]:
        """Return canonical timing segments when available, else legacy ``bpm_segments``."""
        return self.timing_segments if self.timing_segments else self.bpm_segments

    def __getattribute__(self, name: str):
        """Materialize ``beat_audio`` or ``transient_features`` on demand when lazy."""
        if name == "beat_audio":
            value = object.__getattribute__(self, "beat_audio")
            if value.size == 0:
                loader = object.__getattribute__(self, "_beat_audio_loader")
                if loader is not None:
                    return loader()
            return value
        if name == "transient_features":
            value = object.__getattribute__(self, "transient_features")
            if value is not None and value.size == 0:
                loader = object.__getattribute__(self, "_transient_loader")
                if loader is not None:
                    return loader()
            return value
        return object.__getattribute__(self, name)

    @property
    def n_beats(self) -> int:
        """Return the number of integer beats."""
        return int(self.slots.shape[0])


def limit_songs(
    entries: list[training_index.TrainingIndexEntry],
    max_songs: int,
) -> list[training_index.TrainingIndexEntry]:
    """Keep the first ``max_songs`` unique songs in sort order.

    Args:
        entries: Manifest rows already filtered to one split.
        max_songs: Maximum unique songs (-1 keeps all).

    Returns:
        Filtered entries.
    """
    return pc.limit_songs(
        entries,
        max_songs,
        lambda entry: training_index.song_key(
            entry.normalized_bundle, entry.normalized_id
        ),
    )


def filter_source_entries(
    index: training_index.TrainingIndex,
    split: str,
    dataset_config: config.DdclDatasetConfig,
) -> list[training_index.TrainingIndexEntry]:
    """Filter one manifest to a split, obeying bundle/difficulty/ID filters."""
    return pc.filter_and_sort_entries(
        index.entries,
        split,
        include_bundles=dataset_config.include_bundles,
        exclude_bundles=dataset_config.exclude_bundles,
        exclude_difficulties=dataset_config.exclude_difficulties,
        exclude_normalized_ids=dataset_config.exclude_normalized_ids,
    )


def list_split_entries(
    dataset_config: config.DdclDatasetConfig,
    split: str,
) -> list[training_index.TrainingIndexEntry]:
    """Return standard-difficulty rows for one split, optionally song-capped.

    Args:
        dataset_config: Dataset config.
        split: ``train`` or ``val``.

    Returns:
        Manifest rows.

    Raises:
        ValueError: If the split is empty.
    """
    index_path = dataset_config.training_index_path
    index = training_index.load_training_index(index_path)
    entries = filter_source_entries(index, split, dataset_config)
    cap = (
        dataset_config.max_train_songs
        if split == training_index.SPLIT_TRAIN
        else dataset_config.max_val_songs
    )
    entries = limit_songs(entries, cap)
    if not entries:
        raise ValueError(f"no {split} rows in {index_path}")
    return entries


def list_split_sources(
    dataset_config: config.DdclDatasetConfig,
    split: str,
) -> list[tuple[str, list[training_index.TrainingIndexEntry]]]:
    """Return ``(data_root, entries)`` pairs across primary and ``extra_sources``.

    Args:
        dataset_config: Dataset config.
        split: ``train`` or ``val``.

    Returns:
        Non-empty list of ``(data_root, entries)`` pairs in source order,
        obeying bundle/difficulty/ID exclusions and ``max_train_songs`` /
        ``max_val_songs`` across the combined sources.

    Raises:
        ValueError: If no rows remain for ``split``.
    """
    primary_root = resolve_data_root(dataset_config)
    primary_index = training_index.load_training_index(
        dataset_config.training_index_path
    )
    raw_sources: list[tuple[str, list[training_index.TrainingIndexEntry]]] = [
        (primary_root, filter_source_entries(primary_index, split, dataset_config))
    ]
    for src_index_path, src_root in dataset_config.extra_sources:
        src_index = training_index.load_training_index(src_index_path)
        resolved_src_root = src_root.strip() or str(
            training_index.resolve_output_dir(src_index, src_index_path)
        )
        raw_sources.append(
            (
                resolved_src_root,
                filter_source_entries(src_index, split, dataset_config),
            )
        )

    cap = (
        dataset_config.max_train_songs
        if split == training_index.SPLIT_TRAIN
        else dataset_config.max_val_songs
    )
    remaining_songs = cap if cap >= 0 else -1
    results: list[tuple[str, list[training_index.TrainingIndexEntry]]] = []
    for root, entries in raw_sources:
        if not entries:
            continue
        if remaining_songs == 0:
            break
        if remaining_songs > 0:
            entries = limit_songs(entries, remaining_songs)
            unique_songs = {
                training_index.song_key(e.normalized_bundle, e.normalized_id)
                for e in entries
            }
            remaining_songs = max(0, remaining_songs - len(unique_songs))
        results.append((root, entries))
    if not results:
        raise ValueError(
            f"no {split} rows in {dataset_config.training_index_path}"
            + (
                f" (+ {len(dataset_config.extra_sources)} extra_sources)"
                if dataset_config.extra_sources
                else ""
            )
        )
    return results


def resolve_data_root(dataset_config: config.DdclDatasetConfig) -> str:
    """Resolve the prepared output root for audio and chart paths.

    Args:
        dataset_config: Dataset config.

    Returns:
        Absolute data root as a string.
    """
    return pc.resolve_data_root(dataset_config, training_index)


MIN_BEAT_CACHE_FREE_BYTES = 15 * 1024 * 1024 * 1024
BEAT_CACHE_MAX_GIB_ENV_VAR = disk_cache.BEAT_MERT_CACHE_MAX_GIB_ENV_VAR
DEFAULT_BEAT_CACHE_MAX_GIB = disk_cache.DEFAULT_BEAT_MERT_CACHE_MAX_GIB
VAL_BEAT_CACHE_MAX_GIB_ENV_VAR = disk_cache.VAL_BEAT_MERT_CACHE_MAX_GIB_ENV_VAR
DEFAULT_VAL_BEAT_CACHE_MAX_GIB = disk_cache.DEFAULT_VAL_BEAT_MERT_CACHE_MAX_GIB
CONSTRAINED_RAM_GIB = 20.0
CONSTRAINED_RAM_MAX_SONGS = 64
HIGH_RAM_RESIDENT_GIB = 40.0
HIGH_RAM_VAL_RESIDENT_GIB = 48.0
HIGH_RAM_RUNTIME_RESERVE_GIB = 23.0
MIN_ANON_RAM_HEADROOM_GIB = 6.0
VAL_ANON_RAM_FRACTION = 0.38
VAL_ANON_RAM_MAX_GIB = 30.0


def should_materialize_lazy_ssl_in_ram(split: str = "train") -> bool:
    """Return True when lazy SSL blocks should stay in anonymous RAM.

    On ``>= 40 GiB`` hosts (e.g. 52 GiB Colab L4 / T4-high-mem), keeping the
    bounded train ``LazyMertBeatCache`` working set in anonymous RAM prevents
    OS page-cache pressure from stalling ``itgpt-batch-copy`` in disk page
    faults. On ``>= 48 GiB`` hosts, validation entries also materialize into
    anonymous RAM up to :func:`resolve_val_anon_cache_bytes` so ``kswapd``
    train-read churn never evicts ``v1/val/*.npy`` between validation epochs.
    """
    norm_split = str(split).strip().lower()
    if norm_split not in ("train", "val"):
        return False
    mem_gib = resolve_facade_hook(
        "read_system_ram_gib", read_system_ram_gib, "_read_system_ram_gib"
    )()
    if mem_gib is None:
        return False
    threshold = (
        HIGH_RAM_VAL_RESIDENT_GIB if norm_split == "val" else HIGH_RAM_RESIDENT_GIB
    )
    return mem_gib >= threshold


def read_available_ram_bytes() -> int | None:
    """Return available Linux/POSIX host RAM in bytes from ``/proc/meminfo``."""
    meminfo = pathlib.Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    except OSError:
        return None
    return None


def resolve_transient_lazy_cache_budget(
    requested: int,
    *,
    split: str = "train",
) -> tuple[int, int, int | None]:
    """Return ``(max_songs, max_bytes, min_avail_ram_bytes)`` for lazy transient LRU."""
    req = max(1, int(requested))
    env_cap = os.environ.get("STEPCOVNET_LAZY_MERT_MAX_SONGS", "").strip()
    if env_cap:
        req = min(req, max(1, int(env_cap)))
    mem_gib = resolve_facade_hook(
        "read_system_ram_gib", read_system_ram_gib, "_read_system_ram_gib"
    )()
    split_l = str(split).strip().lower()
    if mem_gib is None:
        return req, 512 * 1024 * 1024, None
    if mem_gib <= CONSTRAINED_RAM_GIB:
        cap = 2 if split_l == "val" else 8
        return min(req, cap), 128 * 1024 * 1024, 2 * 1024 * 1024 * 1024
    if mem_gib >= HIGH_RAM_RESIDENT_GIB:
        # Hold full multi-corpus val transient sets (~1.5 GiB at 88ch) without
        # LRU thrash on >=40 GiB Colab/TPU hosts while keeping 6 GiB headroom.
        # Decoupled from val_lazy_cache_cap (72) which sizes the 10x heavier SSL cache.
        if split_l == "val":
            return min(req, 512), 2560 * 1024 * 1024, 6 * 1024 * 1024 * 1024
        return min(req, 256), 1024 * 1024 * 1024, 6 * 1024 * 1024 * 1024
    cap = val_lazy_cache_cap(mem_gib) if split_l == "val" else 128
    return min(req, cap), 512 * 1024 * 1024, 4 * 1024 * 1024 * 1024


def _read_proc_meminfo_gib(prefix: str) -> float | None:
    """Return a Linux ``/proc/meminfo`` kB field converted to GiB."""
    meminfo = pathlib.Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith(prefix):
                parts = line.split()
                if len(parts) >= 2:
                    return float(int(parts[1])) / (1024.0 * 1024.0)
    except (OSError, ValueError):
        return None
    return None


def read_system_ram_gib() -> float | None:
    """Return total Linux/POSIX host RAM in GiB from ``/proc/meminfo``."""
    return _read_proc_meminfo_gib("MemTotal:")


def read_available_ram_gib() -> float | None:
    """Return available Linux/POSIX host RAM in GiB from ``/proc/meminfo``."""
    return _read_proc_meminfo_gib("MemAvailable:")


def resolve_beat_mert_cache_dir() -> pathlib.Path | None:
    """Return local-SSD beat-aligned MERT cache dir on POSIX/WSL/Colab hosts.

    Returns an existing populated cache directory even when free disk space is
    below ``MIN_BEAT_CACHE_FREE_BYTES`` so reused sessions keep read hits while
    per-file write guards prevent additional disk growth. Also prunes stale
    entries exceeding ``STEPCOVNET_BEAT_MERT_CACHE_MAX_GIB`` once on startup.
    """
    if (
        os.environ.get("STEPCOVNET_BEAT_MERT_CACHE", "").strip() == "0"
        or os.environ.get("STEPCOVNET_WSL_EXT4_MERT_CACHE", "").strip() == "0"
    ):
        return None
    max_bytes = disk_cache.resolve_cache_max_bytes(
        BEAT_CACHE_MAX_GIB_ENV_VAR, DEFAULT_BEAT_CACHE_MAX_GIB
    )
    for env_key in ("STEPCOVNET_BEAT_MERT_CACHE_DIR", "STEPCOVNET_EXT4_MERT_CACHE_DIR"):
        override = os.environ.get(env_key, "").strip()
        if override:
            override_dir = pathlib.Path(override)
            if override_dir.is_dir():
                disk_cache.enforce_disk_cache_budget(
                    override_dir, max_bytes=max_bytes, suffixes=(".npy",)
                )
            return override_dir
    if os.name != "posix":
        return None
    cache_root = disk_cache.resolve_xdg_cache_dir()
    if features.is_windows_drvfs_path(cache_root):
        return None
    cache_dir = cache_root / "stepcovnet" / "mert_beats_cache" / "v1"
    if cache_dir.is_dir():
        disk_cache.enforce_disk_cache_budget(
            cache_dir, max_bytes=max_bytes, suffixes=(".npy",)
        )
        with contextlib.suppress(OSError):
            if any(cache_dir.glob("*.npy")) or (
                (cache_dir / "val").is_dir() and any((cache_dir / "val").glob("*.npy"))
            ):
                return cache_dir
    probe = cache_root
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        if shutil.disk_usage(probe).free < MIN_BEAT_CACHE_FREE_BYTES:
            return None
    except OSError:
        return None
    return cache_dir


def resolve_split_beat_cache_dir(
    base_dir: pathlib.Path | None,
    split: str,
) -> tuple[pathlib.Path | None, int]:
    """Resolve split-isolated SSD beat-cache directory and byte budget.

    Keeps validation SSD beat caches in ``<base_dir>/val`` with an independent
    ``STEPCOVNET_VAL_BEAT_MERT_CACHE_MAX_GIB`` cap so large training corpora
    never fill the shared budget and starve validation cache hits.
    """
    is_val = str(split).strip().lower() == "val"
    max_bytes = (
        disk_cache.resolve_cache_max_bytes(
            VAL_BEAT_CACHE_MAX_GIB_ENV_VAR, DEFAULT_VAL_BEAT_CACHE_MAX_GIB
        )
        if is_val
        else disk_cache.resolve_cache_max_bytes(
            BEAT_CACHE_MAX_GIB_ENV_VAR, DEFAULT_BEAT_CACHE_MAX_GIB
        )
    )
    if base_dir is None:
        return None, max_bytes
    split_dir = (base_dir / "val") if is_val else base_dir
    if is_val and split_dir.is_dir():
        disk_cache.enforce_disk_cache_budget(
            split_dir, max_bytes=max_bytes, suffixes=(".npy",)
        )
    return split_dir, max_bytes


def val_lazy_cache_cap(mem_gib: float | None, *, has_ssd_cache: bool = False) -> int:
    """Single source of truth for per-host validation song cache capacity.

    Shared by ``effective_lazy_cache_size(..., split="val")`` and Stage-1 eval
    page-cache retention (``predict.should_drop_eval_page_cache``) so cache
    sizing and ``POSIX_FADV_DONTNEED`` thresholds can never drift apart.

    When ``has_ssd_cache=True`` on ``>= 40 GiB`` hosts, retaining up to
    ``320`` (``>= 48 GiB``) or ``128`` (``>= 40 GiB``) song descriptors lets
    validation stay warm across epochs without ``POSIX_FADV_DONTNEED`` churn
    (pinned in byte-budgeted anonymous RAM on ``>= 48 GiB`` hosts via
    :func:`resolve_val_anon_cache_bytes`, and file-backed ``np.memmap`` views
    for overflow or ``40–48 GiB`` hosts).
    """
    if mem_gib is None:
        return 64
    if mem_gib <= CONSTRAINED_RAM_GIB:
        return 2
    if mem_gib >= 48.0:
        return 320 if has_ssd_cache else 72
    if mem_gib >= 40.0:
        return 128 if has_ssd_cache else 32
    return 8


def resolve_val_anon_cache_bytes(split: str) -> int | None:
    """Return anonymous-RAM byte budget for validation ``LazyMertBeatCache`` entries.

    On ``>= 48 GiB`` hosts (e.g. 53 GiB Colab L4 / 83.5 GiB A100), pins up to
    ``38%`` of host RAM (capped at ``30 GiB``, i.e. ``~20.1 GiB`` on L4) for
    validation SSL arrays so ``kswapd`` train reads cannot evict validation
    entries to SSD, while overflowing entries fall back cleanly to file-backed
    ``np.memmap``. Returns ``None`` on smaller hosts or non-val splits.
    """
    if str(split).strip().lower() != "val":
        return None
    mem_gib = resolve_facade_hook(
        "read_system_ram_gib", read_system_ram_gib, "_read_system_ram_gib"
    )()
    if mem_gib is None or mem_gib < HIGH_RAM_VAL_RESIDENT_GIB:
        return None
    budget_gib = min(VAL_ANON_RAM_MAX_GIB, float(mem_gib) * VAL_ANON_RAM_FRACTION)
    return int(budget_gib * float(1024**3))


def resolve_val_anon_min_avail_bytes(split: str) -> int | None:
    """Return live ``MemAvailable`` safety floor for validation anonymous-RAM pinning.

    Prevents Linux OOM SIGKILL (-9) on large training corpora (where eager
    transient/sidecar arrays consume substantial RAM before validation runs) by
    denying further anonymous-RAM pins and falling back to zero-copy
    ``np.memmap`` once remaining ``MemAvailable`` would drop below
    :data:`MIN_ANON_RAM_HEADROOM_GIB`.
    """
    if resolve_val_anon_cache_bytes(split) is None:
        return None
    return int(MIN_ANON_RAM_HEADROOM_GIB * float(1024**3))


def resolve_val_anon_cache_cap(split: str) -> int | None:
    """Return anonymous-RAM song cap for validation ``LazyMertBeatCache`` entries.

    Returns ``None`` on ``>= 48 GiB`` hosts where :func:`resolve_val_anon_cache_bytes`
    governs anonymous RAM retention by exact byte footprint; on smaller hosts,
    bounds non-``np.memmap`` fallback arrays to
    ``val_lazy_cache_cap(..., has_ssd_cache=False)`` while allowing zero-heap-RAM
    file-backed ``np.memmap`` views up to ``max_songs``.
    """
    if str(split).strip().lower() != "val":
        return None
    if resolve_val_anon_cache_bytes(split) is not None:
        return None
    mem_gib = resolve_facade_hook(
        "read_system_ram_gib", read_system_ram_gib, "_read_system_ram_gib"
    )()
    return val_lazy_cache_cap(mem_gib, has_ssd_cache=False)


def evict_beat_cache_for_space(
    cache_dir: pathlib.Path,
    needed_bytes: int,
    *,
    min_free_bytes: int = MIN_BEAT_CACHE_FREE_BYTES,
    min_age_seconds: float = 60.0,
    protected_filenames: Iterable[str] = (),
    max_evict: int = 8,
) -> int:
    """Evict oldest stale ``*.npy`` SSD beat-cache files when below disk floor.

    Skips files modified within ``min_age_seconds``, skips any file in
    ``protected_filenames`` (currently held open via ``np.memmap``), and stops
    early if unlinking stops increasing free space (e.g. open FD held by
    another handle) so a single call can never wipe the cache directory.
    """
    target_free = int(min_free_bytes) + max(0, int(needed_bytes))
    try:
        prev_free = shutil.disk_usage(cache_dir).free
        if prev_free >= target_free:
            return 0
    except OSError:
        return 0
    protected = {str(pathlib.Path(str(p)).resolve()) for p in protected_filenames}
    cutoff = time.time() - max(0.0, float(min_age_seconds))
    candidates: list[tuple[float, pathlib.Path]] = []
    try:
        for path in cache_dir.glob("*.npy"):
            if path.name.startswith("."):
                continue
            if str(path.resolve()) in protected:
                continue
            try:
                st = path.stat()
            except OSError:
                continue
            if st.st_mtime <= cutoff:
                candidates.append((st.st_mtime, path))
    except OSError:
        return 0
    candidates.sort(key=lambda item: item[0])
    evicted = 0
    stalled_unlinks = 0
    for _, path in candidates[: max(1, int(max_evict))]:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
            evicted += 1
        try:
            cur_free = shutil.disk_usage(cache_dir).free
            if cur_free >= target_free:
                break
            if cur_free <= prev_free:
                stalled_unlinks += 1
                if stalled_unlinks >= 2:
                    break
            else:
                stalled_unlinks = 0
            prev_free = cur_free
        except OSError:
            break
    return evicted


def effective_lazy_cache_size(
    requested: int,
    *,
    has_ssd_cache: bool,
    n_ssl_streams: int = 1,
    split: str = "train",
    n_frames_per_beat: int = 24,
) -> int:
    """Cap in-RAM LRU song count by host RAM, split, frame rate, and SSL width.

    On <=20 GiB hosts:
    - ``split == "val"`` iterates sequentially song-by-song, so capping at 2
      songs preserves 100% same-song multi-difficulty reuse while preventing
      ~2 GiB of dead val tensors from leaking into RAM after Ep 2 eval.
    - Tri-SSL (``n_ssl_streams >= 3``) is capped at 8 songs (~0.8 GiB) even
      without SSD caching so train + val + KD teacher + CUDA context never
      trigger Linux OOM SIGKILL (-9).
    - Single/dual-SSL with SSD caching uses ``64 // streams`` (64 / 32).
    """
    if requested <= 0:
        return int(requested)
    env_cap = os.environ.get("STEPCOVNET_LAZY_MERT_MAX_SONGS", "").strip()
    if env_cap:
        return min(int(requested), max(1, int(env_cap)))
    mem_gib = resolve_facade_hook(
        "read_system_ram_gib", read_system_ram_gib, "_read_system_ram_gib"
    )()
    streams = max(1, int(n_ssl_streams))
    is_val = str(split).strip().lower() == "val"
    if is_val:
        # Val iterates sequentially in blocks + 1 prefetched next block.
        # Delegate to val_lazy_cache_cap so LRU sizing and eval
        # POSIX_FADV_DONTNEED retention stay locked to one source of truth.
        return min(
            int(requested),
            val_lazy_cache_cap(mem_gib, has_ssd_cache=bool(has_ssd_cache)),
        )
    if mem_gib is not None and mem_gib <= CONSTRAINED_RAM_GIB:
        if streams >= 3:
            return min(int(requested), 8)
        if not has_ssd_cache:
            return int(requested)
        stream_cap = max(8, CONSTRAINED_RAM_MAX_SONGS // streams)
        return min(int(requested), stream_cap)
    if mem_gib is not None and (streams >= 2 or mem_gib >= HIGH_RAM_RESIDENT_GIB):
        # Reserve PyTorch/Inductor/CUDA/OS headroom plus the validation
        # anonymous-RAM budget on >=48 GiB hosts so combined train + val RSS
        # always leaves >=23 GiB free across 48 / 53 / 83.5 GiB machines.
        if mem_gib >= HIGH_RAM_VAL_RESIDENT_GIB:
            val_budget_gib = min(
                VAL_ANON_RAM_MAX_GIB, float(mem_gib) * VAL_ANON_RAM_FRACTION
            )
            base_reserve_gib = HIGH_RAM_RUNTIME_RESERVE_GIB + val_budget_gib
            min_host_cap = 32
        elif mem_gib >= HIGH_RAM_RESIDENT_GIB:
            base_reserve_gib = 31.0
            min_host_cap = 64
        else:
            base_reserve_gib = 27.4
            min_host_cap = 64
        usable_gib = max(0.0, float(mem_gib) - base_reserve_gib)
        frame_mult = 2.0 if int(n_frames_per_beat) >= 48 else 1.0
        per_song_gib = 0.10 * (float(streams) / 3.0) * frame_mult
        host_cap = max(min_host_cap, int(usable_gib / per_song_gib))
        return min(int(requested), host_cap)
    return int(requested)


def beat_mert_cache_path(
    cache_dir: pathlib.Path,
    *,
    song_key: str,
    mert_path: pathlib.Path,
    n_frames: int,
    mert_cache_dtype: str,
    beat_times: np.ndarray,
) -> pathlib.Path | None:
    """Build collision-safe local-SSD ``.npy`` path keyed by audio + beat grid."""
    try:
        stat = mert_path.stat()
    except OSError:
        return None
    beat_arr = np.ascontiguousarray(beat_times, dtype=np.float64)
    stream_hash = hashlib.sha256(beat_arr.tobytes()).hexdigest()[:16]
    n_beats = max(0, int(beat_arr.size) - 1)
    eff_stride = features._resolve_ssl_stride(None)
    stride_tag = f"|s{eff_stride}" if eff_stride > 1 else ""
    raw_key = (
        f"{mert_path.resolve(strict=False)}|{stat.st_mtime_ns}|{stat.st_size}|"
        f"{n_beats}|{mert_cache_dtype}|{int(n_frames)}|{stream_hash}{stride_tag}"
    )
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", song_key).strip("_")[:64] or "song"
    return cache_dir / f"{slug}_{digest}.npy"


def make_lazy_song_loader(
    *,
    cache: LazyMertBeatCache,
    song_key: str,
    audio_key: str,
    beat_times: np.ndarray,
    n_frames: int,
    mert_cache_suffix: str,
    mert_cache_dtype: str = constants.MERT_CACHE_DTYPE_FLOAT32,
    beat_cache_dir: pathlib.Path | None = None,
    keep_in_ram: bool = False,
    max_cache_bytes: int | None = None,
) -> Callable[[int], np.ndarray]:
    """Build a per-song lazy MERT loader backed by ``cache`` and local-SSD cache."""
    mert_path = pathlib.Path(audio_key).with_suffix(mert_cache_suffix)
    resolved_dir = (
        beat_cache_dir if beat_cache_dir is not None else resolve_beat_mert_cache_dir()
    )
    ssd_path = (
        beat_mert_cache_path(
            resolved_dir,
            song_key=song_key,
            mert_path=mert_path,
            n_frames=n_frames,
            mert_cache_dtype=mert_cache_dtype,
            beat_times=beat_times,
        )
        if resolved_dir is not None
        else None
    )
    expected_beats = max(0, int(beat_times.size) - 1)
    expected_dtype = (
        np.float16
        if mert_cache_dtype == constants.MERT_CACHE_DTYPE_FLOAT16
        else np.float32
    )

    def _load_full_song() -> np.ndarray:
        if ssd_path is not None and ssd_path.is_file():
            use_ram = False
            try:
                ssd_size = disk_cache.safe_file_size(ssd_path)
                use_ram = bool(
                    keep_in_ram
                    and ssd_size is not None
                    and ssd_size > 0
                    and cache.try_reserve_anon_bytes(int(ssd_size))
                )
                cached = (
                    np.load(ssd_path, allow_pickle=False)
                    if use_ram
                    else np.load(ssd_path, mmap_mode="r", allow_pickle=False)
                )
                if (
                    cached.ndim >= 3
                    and cached.shape[0] >= expected_beats
                    and cached.shape[1] == n_frames
                    and cached.dtype == expected_dtype
                ):
                    disk_cache.touch_cache_hit(ssd_path)
                    if use_ram:
                        advise_file_dontneed(ssd_path)
                    return cached
                if use_ram:
                    cache.release_thread_anon_reservation()
            except (OSError, ValueError):
                if use_ram:
                    cache.release_thread_anon_reservation()
        spec = features.load_mert_features(
            audio_key,
            cache_suffix=mert_cache_suffix,
            mmap=True,
            preserve_fp16=(expected_dtype == np.float16),
        )
        tensor = features.beats_to_mert_tensor(
            spec,
            beat_times,
            n_frames=n_frames,
        )
        advise_file_dontneed(mert_path)
        if mert_cache_dtype == constants.MERT_CACHE_DTYPE_FLOAT16:
            tensor = tensor.astype(np.float16, copy=False)
        if ssd_path is not None:
            tmp_path: pathlib.Path | None = None
            try:
                ssd_path.parent.mkdir(parents=True, exist_ok=True)
                eff_max_cache_bytes = (
                    int(max_cache_bytes)
                    if max_cache_bytes is not None
                    else disk_cache.resolve_cache_max_bytes(
                        BEAT_CACHE_MAX_GIB_ENV_VAR, DEFAULT_BEAT_CACHE_MAX_GIB
                    )
                )
                if disk_cache.can_write_to_cache(
                    ssd_path.parent,
                    int(tensor.nbytes),
                    min_free_bytes=MIN_BEAT_CACHE_FREE_BYTES,
                    max_bytes=eff_max_cache_bytes,
                    suffixes=(".npy",),
                ):
                    tmp_path = ssd_path.with_name(
                        f".{ssd_path.name}.{os.getpid()}.{threading.get_ident()}.tmp.npy"
                    )
                    with tmp_path.open("wb") as handle:
                        np.save(handle, tensor)
                    tmp_path.replace(ssd_path)
                    disk_cache.record_cache_write(
                        ssd_path.parent,
                        disk_cache.safe_file_size(ssd_path) or int(tensor.nbytes),
                        suffixes=(".npy",),
                    )
                    if keep_in_ram and cache.try_reserve_anon_bytes(
                        int(tensor.nbytes), already_allocated=True
                    ):
                        advise_file_dontneed(ssd_path)
                        return tensor
                    try:
                        return np.load(ssd_path, mmap_mode="r", allow_pickle=False)
                    except (OSError, ValueError):
                        pass
            except OSError:
                if tmp_path is not None:
                    with contextlib.suppress(OSError):
                        tmp_path.unlink(missing_ok=True)
        return tensor

    def _load_prefix(n_beats: int) -> np.ndarray:
        return cache.get_or_load(song_key, _load_full_song)[:n_beats]

    _load_prefix._lazy_cache = cache  # type: ignore[attr-defined]
    _load_prefix._lazy_song_key = song_key  # type: ignore[attr-defined]
    _load_prefix._lazy_ssd_path = ssd_path  # type: ignore[attr-defined]
    _load_prefix._lazy_source_paths = (mert_path,)  # type: ignore[attr-defined]
    return _load_prefix


def _check_transient_shape(
    sidecar_path: pathlib.Path,
    shape: tuple[int, ...],
    *,
    expected_dim: int | None,
) -> None:
    if (
        len(shape) != 3
        or shape[1] != constants.TRANSIENT_FRAMES_PER_BEAT
        or (expected_dim is not None and shape[2] != int(expected_dim))
        or shape[2] <= 0
    ):
        dim_desc = (
            str(expected_dim)
            if expected_dim is not None
            else str(constants.TRANSIENT_FEATURE_DIM)
        )
        raise ValueError(
            f"Transient sidecar {sidecar_path} expected shape "
            f"(n_beats, {constants.TRANSIENT_FRAMES_PER_BEAT}, "
            f"{dim_desc}), got {shape}"
        )


def validate_transient_features_array(
    audio_path: str | pathlib.Path,
    cache_suffix: str,
    *,
    expected_dim: int | None = constants.TRANSIENT_FEATURE_DIM,
) -> tuple[pathlib.Path, tuple[int, ...], np.dtype]:
    """Validate a ``.npy`` transient sidecar header via ``mmap_mode="r"``."""
    sidecar_path = pathlib.Path(audio_path).with_suffix(cache_suffix)
    if not sidecar_path.is_file():
        raise FileNotFoundError(
            f"Transient sidecar file not found: {sidecar_path} "
            "(run scripts/extract_transient_features.py first)"
        )
    arr = np.load(sidecar_path, mmap_mode="r", allow_pickle=False)
    shape = tuple(int(dim) for dim in arr.shape)
    dtype = np.dtype(arr.dtype)
    del arr
    _check_transient_shape(sidecar_path, shape, expected_dim=expected_dim)
    return sidecar_path, shape, dtype


def _sidecar_output_tail(paths: Sequence[pathlib.Path]) -> tuple[int, int]:
    """Read combined ``(frames, channels)`` tail shape via mmap headers only."""
    frames = 0
    total_dim = 0
    for idx, path in enumerate(paths):
        mm = np.load(path, mmap_mode="r", allow_pickle=False)
        if idx == 0:
            frames = int(mm.shape[1])
        total_dim += int(mm.shape[2])
        del mm
    return frames, total_dim


def make_lazy_transient_loader(
    *,
    cache: LazyMertBeatCache,
    song_key: str,
    sidecar_paths: Sequence[pathlib.Path],
    max_group_beats: int,
    base_dtype: np.dtype,
    output_shape_tail: tuple[int, int] | None = None,
) -> Callable[[int], np.ndarray]:
    """Build a per-song bounded-LRU lazy loader for single- or multi-stream transients."""
    resolved_paths = tuple(pathlib.Path(p) for p in sidecar_paths)
    target_dtype = np.dtype(base_dtype)
    target_beats = max(0, int(max_group_beats))

    def _load_full_song() -> np.ndarray:
        mmaps: list[np.ndarray] = []
        try:
            for path in resolved_paths:
                mmaps.append(np.load(path, mmap_mode="r", allow_pickle=False))
            if len(mmaps) == 1:
                sliced = slice_or_pad_transient(mmaps[0], target_beats)
                return (
                    np.array(sliced, copy=True)
                    if isinstance(sliced, np.memmap)
                    else sliced
                )
            padded_parts = [slice_or_pad_transient(arr, target_beats) for arr in mmaps]
            cast_parts = [padded_parts[0]] + [
                part.astype(target_dtype, copy=False) for part in padded_parts[1:]
            ]
            return np.concatenate(cast_parts, axis=-1)
        finally:
            mmaps.clear()
            for path in resolved_paths:
                advise_file_dontneed(path)

    def _load_prefix(n_beats: int) -> np.ndarray:
        if n_beats <= 0:
            frames, total_dim = (
                output_shape_tail
                if output_shape_tail is not None
                else _sidecar_output_tail(resolved_paths)
            )
            empty = np.empty((0, frames, total_dim), dtype=target_dtype)
            empty.setflags(write=False)
            return empty
        return cache.get_or_load(song_key, _load_full_song)[:n_beats]

    _load_prefix._lazy_cache = cache  # type: ignore[attr-defined]
    _load_prefix._lazy_song_key = song_key  # type: ignore[attr-defined]
    _load_prefix._lazy_source_paths = resolved_paths  # type: ignore[attr-defined]
    return _load_prefix


def load_transient_features_array(
    audio_path: str | pathlib.Path,
    cache_suffix: str,
    *,
    expected_dim: int | None = constants.TRANSIENT_FEATURE_DIM,
) -> np.ndarray:
    """Load precomputed ``.npy`` transient/stems sidecar features aligned with beat audio.

    Args:
        audio_path: Song audio path used to resolve sibling sidecar filename.
        cache_suffix: Sibling ``.npy`` suffix (e.g. ``.transient_24f.npy``).
        expected_dim: Expected trailing channel width, or ``None`` to accept any
            positive channel width.

    Returns:
        Array of shape ``(n_beats, 24, C)``.

    Raises:
        FileNotFoundError: If the transient cache file does not exist.
        ValueError: If the loaded array shape is invalid.
    """
    sidecar_path = pathlib.Path(audio_path).with_suffix(cache_suffix)
    if not sidecar_path.is_file():
        raise FileNotFoundError(
            f"Transient sidecar file not found: {sidecar_path} "
            "(run scripts/extract_transient_features.py first)"
        )
    arr = np.load(sidecar_path, allow_pickle=False)
    _check_transient_shape(
        sidecar_path,
        tuple(int(dim) for dim in arr.shape),
        expected_dim=expected_dim,
    )
    return arr


def slice_or_pad_transient(arr: np.ndarray, n_beats: int) -> np.ndarray:
    """Slice ``arr`` to ``n_beats`` or zero-pad tail when chart is longer."""
    if arr.shape[0] >= n_beats:
        return arr[:n_beats]
    pad = np.zeros(
        (n_beats - arr.shape[0], arr.shape[1], arr.shape[2]),
        dtype=arr.dtype,
    )
    return np.concatenate([arr, pad], axis=0)


__all__ = [
    "BEAT_CACHE_MAX_GIB_ENV_VAR",
    "CONSTRAINED_RAM_GIB",
    "CONSTRAINED_RAM_MAX_SONGS",
    "DEFAULT_BEAT_CACHE_MAX_GIB",
    "DEFAULT_VAL_BEAT_CACHE_MAX_GIB",
    "DdclChart",
    "HIGH_RAM_RESIDENT_GIB",
    "HIGH_RAM_VAL_RESIDENT_GIB",
    "LazyMertBeatCache",
    "MIN_ANON_RAM_HEADROOM_GIB",
    "MIN_BEAT_CACHE_FREE_BYTES",
    "VAL_BEAT_CACHE_MAX_GIB_ENV_VAR",
    "beat_mert_cache_path",
    "effective_lazy_cache_size",
    "evict_beat_cache_for_space",
    "extract_lazy_chart_meta",
    "extract_lazy_transient_meta",
    "filter_source_entries",
    "is_lazy_transient_chart",
    "limit_songs",
    "list_split_entries",
    "list_split_sources",
    "load_transient_features_array",
    "make_lazy_song_loader",
    "make_lazy_transient_loader",
    "read_available_ram_bytes",
    "read_available_ram_gib",
    "read_system_ram_gib",
    "resolve_beat_mert_cache_dir",
    "resolve_data_root",
    "resolve_facade_hook",
    "resolve_split_beat_cache_dir",
    "resolve_transient_lazy_cache_budget",
    "resolve_val_anon_cache_bytes",
    "resolve_val_anon_cache_cap",
    "resolve_val_anon_min_avail_bytes",
    "should_materialize_lazy_ssl_in_ram",
    "slice_or_pad_transient",
    "val_lazy_cache_cap",
    "validate_transient_features_array",
]
