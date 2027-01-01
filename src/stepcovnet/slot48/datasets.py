"""Chart windows for DDCL ConvLSTM placement training and eval."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from stepcovnet.slot48 import constants, dataset_cache, dataset_charts, features

# Expose underlying shutil module so tests can patch datasets.shutil.disk_usage cleanly.
shutil = dataset_cache.shutil

# Public constants & cache/chart symbols re-exported from cohesive siblings.
BEAT_CACHE_MAX_GIB_ENV_VAR = dataset_cache.BEAT_CACHE_MAX_GIB_ENV_VAR
CONSTRAINED_RAM_GIB = dataset_cache.CONSTRAINED_RAM_GIB
CONSTRAINED_RAM_MAX_SONGS = dataset_cache.CONSTRAINED_RAM_MAX_SONGS
DEFAULT_BEAT_CACHE_MAX_GIB = dataset_cache.DEFAULT_BEAT_CACHE_MAX_GIB
DEFAULT_VAL_BEAT_CACHE_MAX_GIB = dataset_cache.DEFAULT_VAL_BEAT_CACHE_MAX_GIB
HIGH_RAM_RESIDENT_GIB = dataset_cache.HIGH_RAM_RESIDENT_GIB
HIGH_RAM_VAL_RESIDENT_GIB = dataset_cache.HIGH_RAM_VAL_RESIDENT_GIB
MIN_ANON_RAM_HEADROOM_GIB = dataset_cache.MIN_ANON_RAM_HEADROOM_GIB
MIN_BEAT_CACHE_FREE_BYTES = dataset_cache.MIN_BEAT_CACHE_FREE_BYTES
VAL_BEAT_CACHE_MAX_GIB_ENV_VAR = dataset_cache.VAL_BEAT_CACHE_MAX_GIB_ENV_VAR
DdclChart = dataset_cache.DdclChart
LazyMertBeatCache = dataset_cache.LazyMertBeatCache
beat_mert_cache_path = dataset_cache.beat_mert_cache_path
effective_lazy_cache_size = dataset_cache.effective_lazy_cache_size
evict_beat_cache_for_space = dataset_cache.evict_beat_cache_for_space
extract_lazy_chart_meta = dataset_cache.extract_lazy_chart_meta
extract_lazy_transient_meta = dataset_cache.extract_lazy_transient_meta
filter_source_entries = dataset_cache.filter_source_entries
is_lazy_transient_chart = dataset_cache.is_lazy_transient_chart
limit_songs = dataset_cache.limit_songs
list_split_entries = dataset_cache.list_split_entries
list_split_sources = dataset_cache.list_split_sources
load_transient_features_array = dataset_cache.load_transient_features_array
make_lazy_song_loader = dataset_cache.make_lazy_song_loader
make_lazy_transient_loader = dataset_cache.make_lazy_transient_loader
read_available_ram_bytes = dataset_cache.read_available_ram_bytes
read_available_ram_gib = dataset_cache.read_available_ram_gib
read_system_ram_gib = dataset_cache.read_system_ram_gib
resolve_beat_mert_cache_dir = dataset_cache.resolve_beat_mert_cache_dir
resolve_data_root = dataset_cache.resolve_data_root
resolve_split_beat_cache_dir = dataset_cache.resolve_split_beat_cache_dir
resolve_transient_lazy_cache_budget = dataset_cache.resolve_transient_lazy_cache_budget
resolve_val_anon_cache_bytes = dataset_cache.resolve_val_anon_cache_bytes
resolve_val_anon_cache_cap = dataset_cache.resolve_val_anon_cache_cap
resolve_val_anon_min_avail_bytes = dataset_cache.resolve_val_anon_min_avail_bytes
should_materialize_lazy_ssl_in_ram = dataset_cache.should_materialize_lazy_ssl_in_ram
slice_or_pad_transient = dataset_cache.slice_or_pad_transient
val_lazy_cache_cap = dataset_cache.val_lazy_cache_cap
validate_transient_features_array = dataset_cache.validate_transient_features_array

load_ddcl_chart = dataset_charts.load_ddcl_chart
load_split_charts = dataset_charts.load_split_charts

# Non-__all__ compatibility aliases for legacy callers/tests.
_CONSTRAINED_RAM_GIB = CONSTRAINED_RAM_GIB
_CONSTRAINED_RAM_MAX_SONGS = CONSTRAINED_RAM_MAX_SONGS
_MIN_BEAT_CACHE_FREE_BYTES = MIN_BEAT_CACHE_FREE_BYTES
_LazyMertBeatCache = LazyMertBeatCache
_beat_mert_cache_path = beat_mert_cache_path
_effective_lazy_cache_size = effective_lazy_cache_size
_filter_source_entries = filter_source_entries
_limit_songs = limit_songs
_load_transient_features_array = load_transient_features_array
_make_lazy_song_loader = make_lazy_song_loader
_read_system_ram_gib = read_system_ram_gib
_resolve_beat_mert_cache_dir = resolve_beat_mert_cache_dir
_slice_or_pad_transient = slice_or_pad_transient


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
    beat_audio = chart.beat_audio
    stream = chart.stream
    audio_pad = 0.0 if beat_audio.ndim == 3 else float(np.min(beat_audio))
    stream_pad = float(np.min(stream))
    for beat_idx in beat_idxs:
        idx = int(beat_idx)
        audio_fwd.append(
            features.window_at_beat(
                beat_audio,
                memlen,
                idx,
                reverse=False,
                pad_value=audio_pad,
            )
        )
        audio_bwd.append(
            features.window_at_beat(
                beat_audio,
                memlen,
                idx,
                reverse=True,
                pad_value=audio_pad,
            )
        )
        stream_fwd.append(
            features.window_at_beat(
                stream, memlen, idx, reverse=False, pad_value=stream_pad
            )
        )
        stream_bwd.append(
            np.flip(
                features.window_at_beat(
                    stream, memlen, idx, reverse=True, pad_value=stream_pad
                ),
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
    "chart_model_inputs",
    "effective_lazy_cache_size",
    "evict_beat_cache_for_space",
    "extract_lazy_chart_meta",
    "extract_lazy_transient_meta",
    "filter_source_entries",
    "is_lazy_transient_chart",
    "iter_window_batches",
    "limit_songs",
    "list_split_entries",
    "list_split_sources",
    "load_ddcl_chart",
    "load_split_charts",
    "load_transient_features_array",
    "make_lazy_song_loader",
    "make_lazy_transient_loader",
    "read_available_ram_bytes",
    "read_available_ram_gib",
    "read_system_ram_gib",
    "resolve_beat_mert_cache_dir",
    "resolve_data_root",
    "resolve_split_beat_cache_dir",
    "resolve_transient_lazy_cache_budget",
    "resolve_val_anon_cache_bytes",
    "resolve_val_anon_cache_cap",
    "resolve_val_anon_min_avail_bytes",
    "sample_train_batch",
    "should_materialize_lazy_ssl_in_ram",
    "slice_or_pad_transient",
    "val_lazy_cache_cap",
    "validate_transient_features_array",
    "windows_for_indices",
]
