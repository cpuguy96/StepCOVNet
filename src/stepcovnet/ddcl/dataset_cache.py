"""Dataset split discovery, chart container, and lazy MERT/transient caching for DDCL."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import hashlib
import os
import pathlib
import re
import shutil
import sys
import threading
from collections.abc import Callable
from typing import Any

import numpy as np

from stepcovnet import _placement_common as pc
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.ddcl import config, constants, features


def resolve_facade_hook(name: str, default: Any, *aliases: str) -> Any:
    """Resolve ``name`` (or legacy ``aliases``) on ``stepcovnet.ddcl.datasets``."""
    facade = sys.modules.get("stepcovnet.ddcl.datasets")
    if facade is not None:
        for attr in (name, *aliases):
            if hasattr(facade, attr):
                cand = getattr(facade, attr)
                if cand is not default:
                    return cand
    return default


class LazyMertBeatCache:
    """Thread-safe bounded LRU cache of per-song beat-aligned MERT tensors."""

    def __init__(self, max_songs: int) -> None:
        """Initialize the cache with a positive song capacity.

        Args:
            max_songs: Maximum number of songs kept resident in RAM.

        Raises:
            ValueError: If ``max_songs`` is less than 1.
        """
        if max_songs < 1:
            raise ValueError(f"max_songs must be >= 1, got {max_songs}")
        self._max_songs = int(max_songs)
        self._lock = threading.RLock()
        self._cache: collections.OrderedDict[str, np.ndarray] = (
            collections.OrderedDict()
        )

    @property
    def cached_song_count(self) -> int:
        """Return the number of songs currently resident in the LRU cache."""
        with self._lock:
            return len(self._cache)

    def get_or_load(
        self,
        song_key: str,
        loader: Callable[[], np.ndarray],
    ) -> np.ndarray:
        """Return cached beat-aligned MERT tensor or load and cache it.

        Args:
            song_key: Unique ``bundle/id`` song identifier.
            loader: Zero-argument callable producing ``(max_beats, n_frames, ...)``.

        Returns:
            Read-only beat-aligned MERT array for ``song_key``.
        """
        with self._lock:
            cached = self._cache.get(song_key)
            if cached is not None:
                self._cache.move_to_end(song_key)
                return cached
        loaded = loader()
        loaded.setflags(write=False)
        with self._lock:
            existing = self._cache.get(song_key)
            if existing is not None:
                self._cache.move_to_end(song_key)
                return existing
            self._cache[song_key] = loaded
            while len(self._cache) > self._max_songs:
                self._cache.popitem(last=False)
            return loaded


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
    gt_times_sec: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )
    beat_activations: np.ndarray | None = None
    transient_features: np.ndarray | None = None
    hold_start_slots: np.ndarray | None = None
    hold_end_slots: np.ndarray | None = None
    _beat_audio_loader: Callable[[], np.ndarray] | None = dataclasses.field(
        default=None,
        repr=False,
        compare=False,
    )

    def __getattribute__(self, name: str):
        """Materialize ``beat_audio`` on demand for lazy-loaded MERT charts."""
        if name == "beat_audio":
            value = object.__getattribute__(self, "beat_audio")
            if value.size == 0:
                loader = object.__getattribute__(self, "_beat_audio_loader")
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
        if entries:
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
CONSTRAINED_RAM_GIB = 20.0
CONSTRAINED_RAM_MAX_SONGS = 64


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
    """Return local-SSD beat-aligned MERT cache dir on POSIX/WSL/Colab hosts."""
    if (
        os.environ.get("STEPCOVNET_BEAT_MERT_CACHE", "").strip() == "0"
        or os.environ.get("STEPCOVNET_WSL_EXT4_MERT_CACHE", "").strip() == "0"
    ):
        return None
    for env_key in ("STEPCOVNET_BEAT_MERT_CACHE_DIR", "STEPCOVNET_EXT4_MERT_CACHE_DIR"):
        override = os.environ.get(env_key, "").strip()
        if override:
            return pathlib.Path(override)
    if os.name != "posix":
        return None
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    cache_root = pathlib.Path(xdg) if xdg else (pathlib.Path.home() / ".cache")
    if features.is_windows_drvfs_path(cache_root):
        return None
    probe = cache_root
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        if shutil.disk_usage(probe).free < MIN_BEAT_CACHE_FREE_BYTES:
            return None
    except OSError:
        return None
    return cache_root / "stepcovnet" / "mert_beats_cache" / "v1"


def effective_lazy_cache_size(
    requested: int,
    *,
    has_ssd_cache: bool,
) -> int:
    """Cap in-RAM LRU song count on <=20 GiB hosts when SSD beat cache is active."""
    if requested <= 0 or not has_ssd_cache:
        return int(requested)
    env_cap = os.environ.get("STEPCOVNET_LAZY_MERT_MAX_SONGS", "").strip()
    if env_cap:
        return min(int(requested), max(1, int(env_cap)))
    mem_gib = resolve_facade_hook(
        "read_system_ram_gib", read_system_ram_gib, "_read_system_ram_gib"
    )()
    if mem_gib is not None and mem_gib <= CONSTRAINED_RAM_GIB:
        return min(int(requested), CONSTRAINED_RAM_MAX_SONGS)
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
    raw_key = (
        f"{mert_path.resolve(strict=False)}|{stat.st_mtime_ns}|{stat.st_size}|"
        f"{n_beats}|{mert_cache_dtype}|{int(n_frames)}|{stream_hash}"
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
                cached = np.load(ssd_path)
                if (
                    cached.ndim >= 3
                    and cached.shape[0] >= expected_beats
                    and cached.shape[1] == n_frames
                    and cached.dtype == expected_dtype
                ):
                    return cached
            except (OSError, ValueError):
                pass
        spec = features.load_mert_features(
            audio_key,
            cache_suffix=mert_cache_suffix,
            mmap=True,
        )
        tensor = features.beats_to_mert_tensor(
            spec,
            beat_times,
            n_frames=n_frames,
        )
        if mert_cache_dtype == constants.MERT_CACHE_DTYPE_FLOAT16:
            tensor = tensor.astype(np.float16, copy=False)
        if ssd_path is not None:
            tmp_path: pathlib.Path | None = None
            try:
                ssd_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = ssd_path.with_name(
                    f".{ssd_path.name}.{os.getpid()}.{threading.get_ident()}.tmp.npy"
                )
                with tmp_path.open("wb") as handle:
                    np.save(handle, tensor)
                tmp_path.replace(ssd_path)
            except OSError:
                if tmp_path is not None:
                    with contextlib.suppress(OSError):
                        tmp_path.unlink(missing_ok=True)
        return tensor

    def _load_prefix(n_beats: int) -> np.ndarray:
        return cache.get_or_load(song_key, _load_full_song)[:n_beats]

    return _load_prefix


def load_transient_features_array(
    audio_path: str | pathlib.Path,
    cache_suffix: str,
) -> np.ndarray:
    """Load precomputed ``(n_beats, 24, 32)`` transient sidecar features.

    Args:
        audio_path: Song audio path used to resolve sibling sidecar filename.
        cache_suffix: Sibling ``.npy`` suffix (e.g. ``.transient_24f.npy``).

    Returns:
        Array of shape ``(n_beats, 24, 32)``.

    Raises:
        FileNotFoundError: If the transient cache file does not exist.
        ValueError: If the loaded array does not match ``(n_beats, 24, 32)``.
    """
    sidecar_path = pathlib.Path(audio_path).with_suffix(cache_suffix)
    if not sidecar_path.is_file():
        raise FileNotFoundError(
            f"Transient sidecar file not found: {sidecar_path} "
            "(run scripts/extract_transient_features.py first)"
        )
    arr = np.load(sidecar_path, allow_pickle=False)
    if (
        arr.ndim != 3
        or arr.shape[1] != constants.TRANSIENT_FRAMES_PER_BEAT
        or arr.shape[2] != constants.TRANSIENT_FEATURE_DIM
    ):
        raise ValueError(
            f"Transient sidecar {sidecar_path} expected shape "
            f"(n_beats, {constants.TRANSIENT_FRAMES_PER_BEAT}, "
            f"{constants.TRANSIENT_FEATURE_DIM}), got {arr.shape}"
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
    "CONSTRAINED_RAM_GIB",
    "CONSTRAINED_RAM_MAX_SONGS",
    "DdclChart",
    "LazyMertBeatCache",
    "MIN_BEAT_CACHE_FREE_BYTES",
    "beat_mert_cache_path",
    "effective_lazy_cache_size",
    "filter_source_entries",
    "limit_songs",
    "list_split_entries",
    "list_split_sources",
    "load_transient_features_array",
    "make_lazy_song_loader",
    "read_system_ram_gib",
    "resolve_beat_mert_cache_dir",
    "resolve_data_root",
    "resolve_facade_hook",
    "slice_or_pad_transient",
]
