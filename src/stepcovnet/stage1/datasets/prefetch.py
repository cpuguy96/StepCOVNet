"""Lazy song-cache warming, prefetch worker sizing, and chart sampling weights."""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np

from stepcovnet.slot48 import dataset_cache as ddcl_dataset_cache
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import constants

__all__ = [
    "compute_density_subdiv_chart_weights",
    "is_lazy_chart",
    "is_song_warm",
    "resolve_song_prefetch_workers",
    "warm_chart_song",
]


def resolve_song_prefetch_workers(batch_size: int) -> int:
    """Return bounded thread count for concurrent lazy song pre-warming."""
    bs = max(1, int(batch_size))
    if bs <= 1:
        return 1
    cpu_count = os.cpu_count() or 1
    return min(4, bs, max(1, cpu_count))


def is_lazy_chart(chart: ddcl_datasets.DdclChart) -> bool:
    """Return True when ``chart`` defers ``beat_audio`` loading via a lazy loader."""
    try:
        loader = object.__getattribute__(chart, "_beat_audio_loader")
        raw_audio = object.__getattribute__(chart, "beat_audio")
    except AttributeError:
        return False
    return (
        loader is not None and isinstance(raw_audio, np.ndarray) and raw_audio.size == 0
    )


def warm_chart_song(
    chart: ddcl_datasets.DdclChart,
    *,
    protected_keys: frozenset[str] = frozenset(),
) -> None:
    """Warm one lazy song's disk cache/mmap pages in a background lookahead thread.

    Args:
        chart: Representative chart for the song to warm.
        protected_keys: Cache keys that must remain MRU-protected before loading.
    """
    cache, _, ssd_path, source_paths = ddcl_dataset_cache.extract_lazy_chart_meta(chart)
    if ssd_path is not None and ssd_path.is_file():
        ddcl_dataset_cache.advise_file_willneed(ssd_path)
    else:
        for path in source_paths:
            ddcl_dataset_cache.advise_file_willneed(path)
    if cache is not None and protected_keys:
        cache.prioritize_keys(protected_keys)
    arr = chart.beat_audio
    ddcl_dataset_cache.warm_mmap_array(arr)


def is_song_warm(
    cache: ddcl_dataset_cache.LazyMertBeatCache | None,
    song_key: str,
    warmed_keys: set[str],
) -> bool:
    """Return True if ``song_key`` is already cached or warmed for the active block."""
    if cache is not None:
        return cache.contains(song_key)
    return song_key in warmed_keys


def compute_density_subdiv_chart_weights(
    charts: Sequence[ddcl_datasets.DdclChart],
    *,
    min_density: float = 0.4,
    max_density: float = 2.2,
    density_mult: float = 2.0,
    min_24th_frac: float = 0.05,
    subdiv_24th_mult: float = 2.0,
) -> np.ndarray:
    """Compute per-chart sampling weights emphasizing low/mid-density and 24th-rich charts.

    Upweights charts whose mean step density falls in ``[min_density, max_density]``
    and/or whose 24th-triplet slot share ``sum(slots[:, INDICES_24TH]) / total_steps``
    meets ``min_24th_frac`` while keeping all weights strictly positive and bounded.

    Args:
        charts: Non-empty sequence of loaded DDCL charts.
        min_density: Inclusive lower steps-per-beat bound (default ``0.4``).
        max_density: Inclusive upper steps-per-beat bound (default ``2.2``).
        density_mult: Multiplicative weight when density is in range (default ``2.0``).
        min_24th_frac: Minimum fraction of steps on 24th-triplet slots
            ``(8, 16, 32, 40)`` to qualify as 24th-rich (default ``0.05``).
        subdiv_24th_mult: Multiplicative weight for 24th-rich charts (default ``2.0``).

    Returns:
        Float64 array of positive sampling weights with shape ``(len(charts),)``.

    Raises:
        ValueError: If ``charts`` is empty or multipliers are not positive.
    """
    if not charts:
        raise ValueError("charts must be non-empty")
    if float(density_mult) <= 0.0 or float(subdiv_24th_mult) <= 0.0:
        raise ValueError(
            f"Multipliers must be positive, got density_mult={density_mult}, "
            f"subdiv_24th_mult={subdiv_24th_mult}"
        )
    weights = np.ones((len(charts),), dtype=np.float64)
    for idx, chart in enumerate(charts):
        n_beats = max(1, int(chart.n_beats))
        slots = chart.slots[:n_beats]
        total_steps = float(np.sum(slots))
        dens = total_steps / float(n_beats)
        count_24th = float(np.sum(slots[:, constants.INDICES_24TH]))
        frac_24th = count_24th / max(1.0, total_steps)
        w = 1.0
        if float(min_density) <= dens <= float(max_density):
            w *= float(density_mult)
        if total_steps > 0.0 and frac_24th >= float(min_24th_frac):
            w *= float(subdiv_24th_mult)
        weights[idx] = w
    return weights
