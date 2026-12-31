"""Dataset split discovery, chart container, and lazy MERT/transient caching for DDCL."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import mmap
import os
import pathlib
import re
import shutil
import threading
import time
from collections.abc import Callable, Iterable, Sequence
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
        min_avail_ram_bytes: int | None = None,
    ) -> None:
        super().__init__(max_songs)
        self._max_bytes = int(max_bytes) if max_bytes is not None else None
        self._min_avail_ram_bytes = (
            int(min_avail_ram_bytes) if min_avail_ram_bytes is not None else None
        )
        self._cached_bytes = 0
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
        try:
            loaded = loader()
            loaded.setflags(write=False)
            with self._lock:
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
CONSTRAINED_RAM_GIB = 20.0
CONSTRAINED_RAM_MAX_SONGS = 64
HIGH_RAM_RESIDENT_GIB = 40.0


def should_materialize_lazy_ssl_in_ram(split: str = "train") -> bool:
    """Return True when lazy train SSL blocks should stay in anonymous RAM.

    On ``>= 40 GiB`` hosts (e.g. 52 GiB Colab L4 / T4-high-mem), keeping the
    bounded ``LazyMertBeatCache`` working set in anonymous RAM instead of
    evictable file-backed ``np.memmap`` prevents OS page-cache pressure from
    evicting active ``curr_block`` pages and stalling ``itgpt-batch-copy`` in
    ``folio_wait_bit_common`` disk page faults across block repeats.
    """
    if str(split).strip().lower() != "train":
        return False
    mem_gib = resolve_facade_hook(
        "read_system_ram_gib", read_system_ram_gib, "_read_system_ram_gib"
    )()
    return mem_gib is not None and mem_gib >= HIGH_RAM_RESIDENT_GIB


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


def read_system_ram_gib() -> float | None:
    """Return total Linux/POSIX host RAM in GiB from ``/proc/meminfo``."""
    meminfo = pathlib.Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2:
                    return float(int(parts[1])) / (1024.0 * 1024.0)
    except OSError:
        return None
    return None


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
            if any(cache_dir.glob("*.npy")):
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


def val_lazy_cache_cap(mem_gib: float | None) -> int:
    """Single source of truth for per-host validation song cache capacity.

    Shared by ``effective_lazy_cache_size(..., split="val")`` and Stage-1 eval
    page-cache retention (``predict.should_drop_eval_page_cache``) so cache
    sizing and ``POSIX_FADV_DONTNEED`` thresholds can never drift apart.
    """
    if mem_gib is None:
        return 64
    if mem_gib <= CONSTRAINED_RAM_GIB:
        return 2
    if mem_gib >= 48.0:
        return 72
    if mem_gib >= 40.0:
        return 32
    return 8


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
    if str(split).strip().lower() == "val" and streams >= 2:
        # Val iterates sequentially in blocks of <=4 songs + 1 prefetched next
        # block. Delegate to val_lazy_cache_cap so LRU sizing and eval
        # POSIX_FADV_DONTNEED retention stay locked to one source of truth.
        return min(int(requested), val_lazy_cache_cap(mem_gib))
    if mem_gib is not None and mem_gib <= CONSTRAINED_RAM_GIB:
        if streams >= 3:
            return min(int(requested), 8)
        if not has_ssd_cache:
            return int(requested)
        stream_cap = max(8, CONSTRAINED_RAM_MAX_SONGS // streams)
        return min(int(requested), stream_cap)
    if mem_gib is not None and (streams >= 2 or mem_gib >= HIGH_RAM_RESIDENT_GIB):
        # Reserve PyTorch/Inductor/CUDA pinned buffers + val LRU budget; on
        # >=40/>=48 GiB hosts where train SSL arrays materialize in anonymous
        # heap RAM (keep_in_ram=True) and val retains up to 32/72 songs (~4-8 GiB),
        # bound both single-SSL and multi-SSL caches so combined RSS stays <78%.
        base_reserve_gib = (
            35.0 if mem_gib >= 48.0 else (31.0 if mem_gib >= 40.0 else 27.4)
        )
        usable_gib = max(0.0, float(mem_gib) - base_reserve_gib)
        frame_mult = 2.0 if int(n_frames_per_beat) >= 48 else 1.0
        per_song_gib = 0.10 * (float(streams) / 3.0) * frame_mult
        host_cap = max(64, int(usable_gib / per_song_gib))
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
            try:
                cached = (
                    np.load(ssd_path, allow_pickle=False)
                    if keep_in_ram
                    else np.load(ssd_path, mmap_mode="r", allow_pickle=False)
                )
                if (
                    cached.ndim >= 3
                    and cached.shape[0] >= expected_beats
                    and cached.shape[1] == n_frames
                    and cached.dtype == expected_dtype
                ):
                    disk_cache.touch_cache_hit(ssd_path)
                    if keep_in_ram:
                        advise_file_dontneed(ssd_path)
                    return cached
            except (OSError, ValueError):
                pass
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
                max_cache_bytes = disk_cache.resolve_cache_max_bytes(
                    BEAT_CACHE_MAX_GIB_ENV_VAR, DEFAULT_BEAT_CACHE_MAX_GIB
                )
                if disk_cache.can_write_to_cache(
                    ssd_path.parent,
                    int(tensor.nbytes),
                    min_free_bytes=MIN_BEAT_CACHE_FREE_BYTES,
                    max_bytes=max_cache_bytes,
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
                    if keep_in_ram:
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
    "DdclChart",
    "HIGH_RAM_RESIDENT_GIB",
    "LazyMertBeatCache",
    "MIN_BEAT_CACHE_FREE_BYTES",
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
    "read_system_ram_gib",
    "resolve_beat_mert_cache_dir",
    "resolve_data_root",
    "resolve_facade_hook",
    "resolve_transient_lazy_cache_budget",
    "should_materialize_lazy_ssl_in_ram",
    "slice_or_pad_transient",
    "val_lazy_cache_cap",
    "validate_transient_features_array",
]
