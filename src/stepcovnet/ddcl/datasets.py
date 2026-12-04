"""Chart windows for DDCL ConvLSTM placement training and eval."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import hashlib
import os
import pathlib
import re
import shutil
import threading
from collections.abc import Callable, Iterator

import numpy as np

from stepcovnet import _placement_common as pc
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.ddcl import config, constants, features, slots


class _LazyMertBeatCache:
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


def _limit_songs(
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


def _filter_source_entries(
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
    entries = _filter_source_entries(index, split, dataset_config)
    cap = (
        dataset_config.max_train_songs
        if split == training_index.SPLIT_TRAIN
        else dataset_config.max_val_songs
    )
    entries = _limit_songs(entries, cap)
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
        (primary_root, _filter_source_entries(primary_index, split, dataset_config))
    ]
    for src_index_path, src_root in dataset_config.extra_sources:
        src_index = training_index.load_training_index(src_index_path)
        resolved_src_root = src_root.strip() or str(
            training_index.resolve_output_dir(src_index, src_index_path)
        )
        raw_sources.append(
            (
                resolved_src_root,
                _filter_source_entries(src_index, split, dataset_config),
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
            entries = _limit_songs(entries, remaining_songs)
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


_MIN_BEAT_CACHE_FREE_BYTES = 15 * 1024 * 1024 * 1024
_CONSTRAINED_RAM_GIB = 20.0
_CONSTRAINED_RAM_MAX_SONGS = 64


def _read_system_ram_gib() -> float | None:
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


def _resolve_beat_mert_cache_dir() -> pathlib.Path | None:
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
        if shutil.disk_usage(probe).free < _MIN_BEAT_CACHE_FREE_BYTES:
            return None
    except OSError:
        return None
    return cache_root / "stepcovnet" / "mert_beats_cache" / "v1"


def _effective_lazy_cache_size(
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
    mem_gib = _read_system_ram_gib()
    if mem_gib is not None and mem_gib <= _CONSTRAINED_RAM_GIB:
        return min(int(requested), _CONSTRAINED_RAM_MAX_SONGS)
    return int(requested)


def _beat_mert_cache_path(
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


def _make_lazy_song_loader(
    *,
    cache: _LazyMertBeatCache,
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
        beat_cache_dir if beat_cache_dir is not None else _resolve_beat_mert_cache_dir()
    )
    ssd_path = (
        _beat_mert_cache_path(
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


def _load_transient_features_array(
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


def _slice_or_pad_transient(arr: np.ndarray, n_beats: int) -> np.ndarray:
    """Slice ``arr`` to ``n_beats`` or zero-pad tail when chart is longer."""
    if arr.shape[0] >= n_beats:
        return arr[:n_beats]
    pad = np.zeros(
        (n_beats - arr.shape[0], arr.shape[1], arr.shape[2]),
        dtype=arr.dtype,
    )
    return np.concatenate([arr, pad], axis=0)


def load_ddcl_chart(
    entry: training_index.TrainingIndexEntry,
    data_root: str,
    *,
    memlen: int,
    cache_features: bool = True,
    spec: np.ndarray | None = None,
    shared_beat_audio: np.ndarray | None = None,
    lazy_beat_audio_loader: Callable[[int], np.ndarray] | None = None,
    shared_beat_activations: np.ndarray | None = None,
    pack: prep_models.ParsedSongPack | None = None,
    audio_feature_type: str = constants.AUDIO_FEATURE_LOGMEL,
    n_frames_per_beat: int = constants.N_FRAMES_PER_BEAT,
    mert_cache_suffix: str = constants.MERT_CACHE_SUFFIX,
    use_beat_this_activations: bool = False,
    beat_this_cache_suffix: str = constants.BEAT_THIS_ACT_CACHE_SUFFIX,
    transient_cache_suffix: str = "",
    shared_transient_features: np.ndarray | None = None,
) -> DdclChart:
    """Load beat-grid features and ``M-slot48`` targets for one chart.

    Args:
        entry: Manifest row.
        data_root: Prepared output root.
        memlen: Context length for windows.
        cache_features: Write/read ``*.ddc_mel.npy`` beside audio.
        spec: Optional precomputed audio features shared across difficulties.
        shared_beat_audio: Optional per-song beat-aligned MERT tensor sliced
            zero-copy to ``[:n_beats]`` across difficulties of the same song.
        lazy_beat_audio_loader: Optional callable ``(n_beats) -> beat_audio``
            that defers MERT disk loading until ``chart.beat_audio`` is read.
        shared_beat_activations: Optional per-song beat-aligned Beat This!
            activation tensor sliced zero-copy to ``[:n_beats]``.
        pack: Optional preloaded parsed song metadata/charts.
        audio_feature_type: Beat audio frontend (``logmel`` or ``mert``).
        n_frames_per_beat: Sub-beat frames resampled per beat.
        mert_cache_suffix: Sibling filename suffix for cached MERT arrays.
        use_beat_this_activations: If True, load Beat This! 50 Hz activations
            per beat alongside primary audio features.
        beat_this_cache_suffix: Sibling filename suffix for Beat This!
            activation caches.

    Returns:
        In-memory chart example (or lazy MERT chart when
        ``lazy_beat_audio_loader`` is provided).

    Raises:
        ValueError: If the chart has no onsets or ``audio_feature_type`` is invalid.
    """
    root = pathlib.Path(data_root)
    audio_path = root / entry.audio_relpath
    if pack is None:
        pack = prep_models.load_parsed_song(
            data_root,
            entry.normalized_bundle,
            entry.normalized_id,
        )
    if entry.chart_index < 0 or entry.chart_index >= len(pack.charts):
        raise ValueError(
            f"chart_index {entry.chart_index} out of range for {entry.output_relpath}"
        )
    chart_block = pack.charts[entry.chart_index]
    times = np.asarray(chart_block.times_sec, dtype=np.float64)
    slot_matrix = slots.times_to_slot_matrix(
        times,
        pack.metadata.offset_sec,
        pack.metadata.bpm_segments,
    )
    n_beats = slot_matrix.shape[0]
    beat_times: np.ndarray | None = None
    beat_audio_loader: Callable[[], np.ndarray] | None = None
    if audio_feature_type == constants.AUDIO_FEATURE_MERT:
        if lazy_beat_audio_loader is not None:
            beat_audio = np.empty(0, dtype=np.float32)

            def _resolve_beats(
                _loader: Callable[[int], np.ndarray] = lazy_beat_audio_loader,
                _n_beats: int = n_beats,
            ) -> np.ndarray:
                return _loader(_n_beats)

            beat_audio_loader = _resolve_beats
        elif shared_beat_audio is not None and shared_beat_audio.shape[0] >= n_beats:
            beat_audio = shared_beat_audio[:n_beats]
        else:
            beat_times = slots.beat_times_sec(
                n_beats,
                pack.metadata.offset_sec,
                pack.metadata.bpm_segments,
            )
            if spec is None:
                spec = features.load_mert_features(
                    audio_path, cache_suffix=mert_cache_suffix
                )
            beat_audio = features.beats_to_mert_tensor(
                spec,
                beat_times,
                n_frames=n_frames_per_beat,
            )
    elif audio_feature_type == constants.AUDIO_FEATURE_LOGMEL:
        beat_times = slots.beat_times_sec(
            n_beats,
            pack.metadata.offset_sec,
            pack.metadata.bpm_segments,
        )
        if spec is None:
            spec = features.load_or_compute_logmel(audio_path, cache=cache_features)
        beat_audio = features.zscore_beats(
            features.beats_to_audio_tensor(
                spec,
                beat_times,
                n_frames=n_frames_per_beat,
            )
        )
    else:
        raise ValueError(f"unsupported audio_feature_type: {audio_feature_type!r}")

    beat_activations: np.ndarray | None = None
    if use_beat_this_activations:
        if (
            shared_beat_activations is not None
            and shared_beat_activations.shape[0] >= n_beats
        ):
            beat_activations = shared_beat_activations[:n_beats]
        else:
            if beat_times is None:
                beat_times = slots.beat_times_sec(
                    n_beats,
                    pack.metadata.offset_sec,
                    pack.metadata.bpm_segments,
                )
            act_spec = features.load_beat_this_activations(
                audio_path, cache_suffix=beat_this_cache_suffix
            )
            beat_activations = features.beats_to_beat_activations_tensor(
                act_spec,
                beat_times,
                n_frames=n_frames_per_beat,
            )

    transient_features: np.ndarray | None = None
    if transient_cache_suffix:
        if shared_transient_features is not None:
            transient_features = _slice_or_pad_transient(
                shared_transient_features, n_beats
            )
        else:
            transient_features = _slice_or_pad_transient(
                _load_transient_features_array(audio_path, transient_cache_suffix),
                n_beats,
            )

    stream = slots.stream_features(
        n_beats,
        int(chart_block.summary.meter),
        pack.metadata.bpm_segments,
    )
    hold_start_slots: np.ndarray | None = None
    hold_end_slots: np.ndarray | None = None
    arrow_rows = getattr(chart_block, "arrow_rows", ())
    if len(arrow_rows) == times.size and times.size > 0:
        hs_mask = np.fromiter(
            ("2" in str(row) for row in arrow_rows),
            dtype=bool,
            count=times.size,
        )
        he_mask = np.fromiter(
            ("3" in str(row) for row in arrow_rows),
            dtype=bool,
            count=times.size,
        )
        hold_start_slots = slots.event_times_to_slot_matrix(
            times[hs_mask],
            pack.metadata.offset_sec,
            pack.metadata.bpm_segments,
            n_beats=n_beats,
        )
        hold_end_slots = slots.event_times_to_slot_matrix(
            times[he_mask],
            pack.metadata.offset_sec,
            pack.metadata.bpm_segments,
            n_beats=n_beats,
        )
    return DdclChart(
        song_key=training_index.song_key(
            entry.normalized_bundle,
            entry.normalized_id,
        ),
        difficulty=entry.difficulty.lower(),
        meter=int(chart_block.summary.meter),
        beat_audio=beat_audio,
        stream=stream,
        slots=slot_matrix,
        memlen=memlen,
        offset_sec=float(pack.metadata.offset_sec),
        bpm_segments=tuple(pack.metadata.bpm_segments),
        gt_times_sec=np.sort(times),
        beat_activations=beat_activations,
        transient_features=transient_features,
        hold_start_slots=hold_start_slots,
        hold_end_slots=hold_end_slots,
        _beat_audio_loader=beat_audio_loader,
    )


def load_split_charts(
    dataset_config: config.DdclDatasetConfig,
    split: str,
) -> list[DdclChart]:
    """Load all charts for one split, sharing per-song audio features.

    Args:
        dataset_config: Dataset config.
        split: ``train`` or ``val``.

    Returns:
        Loaded charts.
    """
    sources = list_split_sources(dataset_config, split)
    use_lazy_mert = (
        dataset_config.audio_feature_type == constants.AUDIO_FEATURE_MERT
        and dataset_config.lazy_mert_cache_size > 0
    )
    beat_cache_dir = _resolve_beat_mert_cache_dir() if use_lazy_mert else None
    effective_lazy_size = _effective_lazy_cache_size(
        dataset_config.lazy_mert_cache_size,
        has_ssd_cache=(beat_cache_dir is not None),
    )
    if (
        use_lazy_mert
        and beat_cache_dir is not None
        and effective_lazy_size < dataset_config.lazy_mert_cache_size
    ):
        print(
            f"Local SSD MERT beat cache active ({beat_cache_dir}); capping {split} "
            f"in-RAM LRU cache {dataset_config.lazy_mert_cache_size} -> "
            f"{effective_lazy_size} songs for <={_CONSTRAINED_RAM_GIB:.0f} GiB host.",
            flush=True,
        )
    lazy_cache = _LazyMertBeatCache(effective_lazy_size) if use_lazy_mert else None
    charts: list[DdclChart] = []
    total_songs_est = sum(
        len(
            {
                training_index.song_key(e.normalized_bundle, e.normalized_id)
                for e in ents
            }
        )
        for _, ents in sources
    )
    verbose_songs = total_songs_est <= 100
    global_song_idx = 0
    for src_idx, (data_root, entries) in enumerate(sources):
        grouped: dict[str, list[training_index.TrainingIndexEntry]] = {}
        song_order: list[str] = []
        for entry in entries:
            key = training_index.song_key(entry.normalized_bundle, entry.normalized_id)
            if key not in grouped:
                grouped[key] = []
                song_order.append(key)
            grouped[key].append(entry)
        for song_key in song_order:
            global_song_idx += 1
            group = grouped[song_key]
            audio_key = str(pathlib.Path(data_root) / group[0].audio_relpath)
            pack = prep_models.load_parsed_song(
                data_root,
                group[0].normalized_bundle,
                group[0].normalized_id,
            )
            max_n_beats = 0
            if (
                dataset_config.audio_feature_type == constants.AUDIO_FEATURE_MERT
                or dataset_config.use_beat_this_activations
            ):
                for entry in group:
                    if 0 <= entry.chart_index < len(pack.charts):
                        chart_times = np.asarray(
                            pack.charts[entry.chart_index].times_sec,
                            dtype=np.float64,
                        )
                        if chart_times.size > 0:
                            n_beats_i = slots.times_to_slot_matrix(
                                chart_times,
                                pack.metadata.offset_sec,
                                pack.metadata.bpm_segments,
                            ).shape[0]
                            max_n_beats = max(max_n_beats, n_beats_i)
            song_beat_times = (
                slots.beat_times_sec(
                    max_n_beats,
                    pack.metadata.offset_sec,
                    pack.metadata.bpm_segments,
                )
                if max_n_beats > 0
                else None
            )
            spec: np.ndarray | None = None
            shared_beat_audio: np.ndarray | None = None
            lazy_loader: Callable[[int], np.ndarray] | None = None
            shared_beat_activations: np.ndarray | None = None
            shared_transient_features: np.ndarray | None = None
            if dataset_config.audio_feature_type == constants.AUDIO_FEATURE_MERT:
                if lazy_cache is not None:
                    features.validate_mert_features(
                        audio_key, cache_suffix=dataset_config.mert_cache_suffix
                    )
                    if song_beat_times is not None:
                        lazy_loader = _make_lazy_song_loader(
                            cache=lazy_cache,
                            song_key=f"{src_idx}:{song_key}",
                            audio_key=audio_key,
                            beat_times=song_beat_times,
                            n_frames=dataset_config.n_frames_per_beat,
                            mert_cache_suffix=dataset_config.mert_cache_suffix,
                            mert_cache_dtype=dataset_config.mert_cache_dtype,
                            beat_cache_dir=beat_cache_dir,
                        )
                else:
                    spec = features.load_mert_features(
                        audio_key, cache_suffix=dataset_config.mert_cache_suffix
                    )
                    if song_beat_times is not None:
                        shared_beat_audio = features.beats_to_mert_tensor(
                            spec,
                            song_beat_times,
                            n_frames=dataset_config.n_frames_per_beat,
                        )
                        if (
                            dataset_config.mert_cache_dtype
                            == constants.MERT_CACHE_DTYPE_FLOAT16
                        ):
                            shared_beat_audio = shared_beat_audio.astype(
                                np.float16, copy=False
                            )
                        shared_beat_audio.setflags(write=False)
            else:
                spec = features.load_or_compute_logmel(
                    audio_key,
                    cache=dataset_config.cache_features,
                )

            if dataset_config.use_beat_this_activations and song_beat_times is not None:
                act_spec = features.load_beat_this_activations(
                    audio_key,
                    cache_suffix=dataset_config.beat_this_cache_suffix,
                )
                shared_beat_activations = features.beats_to_beat_activations_tensor(
                    act_spec,
                    song_beat_times,
                    n_frames=dataset_config.n_frames_per_beat,
                )
                shared_beat_activations.setflags(write=False)

            if dataset_config.transient_cache_suffix:
                shared_transient_features = _load_transient_features_array(
                    audio_key,
                    dataset_config.transient_cache_suffix,
                )
                shared_transient_features.setflags(write=False)

            for entry in group:
                charts.append(
                    load_ddcl_chart(
                        entry,
                        data_root,
                        memlen=dataset_config.memlen,
                        cache_features=dataset_config.cache_features,
                        spec=spec,
                        shared_beat_audio=shared_beat_audio,
                        lazy_beat_audio_loader=lazy_loader,
                        shared_beat_activations=shared_beat_activations,
                        pack=pack,
                        audio_feature_type=dataset_config.audio_feature_type,
                        n_frames_per_beat=dataset_config.n_frames_per_beat,
                        mert_cache_suffix=dataset_config.mert_cache_suffix,
                        use_beat_this_activations=dataset_config.use_beat_this_activations,
                        beat_this_cache_suffix=dataset_config.beat_this_cache_suffix,
                        transient_cache_suffix=dataset_config.transient_cache_suffix,
                        shared_transient_features=shared_transient_features,
                    )
                )
            del spec
            if (
                verbose_songs
                or global_song_idx % 100 == 0
                or global_song_idx == total_songs_est
            ):
                mode_tag = " [lazy]" if lazy_cache is not None else ""
                print(
                    f"loaded {split} {global_song_idx}/{total_songs_est} "
                    f"{song_key}: {len(group)} charts, {charts[-1].n_beats} "
                    f"beats{mode_tag}",
                    flush=True,
                )
    print(
        f"loaded {len(charts)} {split} charts from {total_songs_est} songs",
        flush=True,
    )
    return charts


def windows_for_indices(
    chart: DdclChart,
    indices: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build placement inputs for selected beats without a full-chart stack.

    Args:
        chart: Loaded chart.
        indices: Beat indices, shape ``(batch,)``.

    Returns:
        Model input dict with a leading batch axis.

    Raises:
        ValueError: If ``indices`` is empty.
    """
    beat_idxs = np.asarray(indices, dtype=np.int64).reshape(-1)
    if beat_idxs.size < 1:
        raise ValueError("indices must contain at least one beat")
    audio_fwd = []
    audio_bwd = []
    stream_fwd = []
    stream_bwd = []
    memlen = chart.memlen
    audio_pad = 0.0 if chart.beat_audio.ndim == 3 else None
    for beat_idx in beat_idxs:
        idx = int(beat_idx)
        audio_fwd.append(
            features.window_at_beat(
                chart.beat_audio,
                memlen,
                idx,
                reverse=False,
                pad_value=audio_pad,
            )
        )
        audio_bwd.append(
            features.window_at_beat(
                chart.beat_audio,
                memlen,
                idx,
                reverse=True,
                pad_value=audio_pad,
            )
        )
        stream_fwd.append(
            features.window_at_beat(chart.stream, memlen, idx, reverse=False)
        )
        stream_bwd.append(
            np.flip(
                features.window_at_beat(chart.stream, memlen, idx, reverse=True),
                axis=0,
            )
        )
    return {
        "audio_fwd": np.stack(audio_fwd, axis=0).astype(np.float32),
        "audio_bwd": np.stack(audio_bwd, axis=0).astype(np.float32),
        "stream_fwd": np.stack(stream_fwd, axis=0).astype(np.float32),
        "stream_bwd": np.stack(stream_bwd, axis=0).astype(np.float32),
    }


def chart_model_inputs(chart: DdclChart) -> dict[str, np.ndarray]:
    """Return a full-chart batch (one row per beat) for ``model.predict``.

    Args:
        chart: Loaded chart.

    Returns:
        Model input dict with a leading batch axis equal to ``n_beats``.
    """
    return windows_for_indices(chart, np.arange(chart.n_beats, dtype=np.int64))


def iter_window_batches(
    chart: DdclChart,
    *,
    batch_size: int = constants.PREDICT_BEAT_BATCH,
) -> Iterator[np.ndarray]:
    """Yield beat-index batches for GPU-safe eval.

    Args:
        chart: Loaded chart.
        batch_size: Beats per predict call.

    Yields:
        np.ndarray: Integer beat indices of shape ``(batch,)``.

    Raises:
        ValueError: If ``batch_size`` is not positive.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    n_beats = chart.n_beats
    for start in range(0, n_beats, batch_size):
        end = min(n_beats, start + batch_size)
        yield np.arange(start, end, dtype=np.int64)


def sample_train_batch(
    charts: list[DdclChart],
    *,
    batch_size: int,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Sample random beats across charts.

    Args:
        charts: Loaded train charts.
        batch_size: Beats per batch.
        rng: NumPy generator.

    Returns:
        ``(inputs, slots)`` for ``model.fit``.

    Raises:
        ValueError: If ``charts`` is empty or ``batch_size`` is not positive.
    """
    if not charts:
        raise ValueError("charts must be non-empty")
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    audio_fwd = []
    audio_bwd = []
    stream_fwd = []
    stream_bwd = []
    labels = []
    for _ in range(batch_size):
        chart = charts[int(rng.integers(0, len(charts)))]
        beat_idx = int(rng.integers(0, chart.n_beats))
        windows = windows_for_indices(chart, np.array([beat_idx], dtype=np.int64))
        audio_fwd.append(windows["audio_fwd"][0])
        audio_bwd.append(windows["audio_bwd"][0])
        stream_fwd.append(windows["stream_fwd"][0])
        stream_bwd.append(windows["stream_bwd"][0])
        labels.append(chart.slots[beat_idx])
    inputs = {
        "audio_fwd": np.stack(audio_fwd, axis=0),
        "audio_bwd": np.stack(audio_bwd, axis=0),
        "stream_fwd": np.stack(stream_fwd, axis=0),
        "stream_bwd": np.stack(stream_bwd, axis=0),
    }
    return inputs, np.stack(labels, axis=0)
