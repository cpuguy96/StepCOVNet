"""Lazy song-cache warming, prefetch worker sizing, and chart sampling weights."""

from __future__ import annotations

import contextlib
import mmap
import os
from collections.abc import Sequence

import numpy as np

from stepcovnet.dataset_prep import acoustic_balance
from stepcovnet.slot48 import dataset_cache as ddcl_dataset_cache
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.slot48 import features as ddcl_features
from stepcovnet.stage1 import constants

__all__ = [
    "compute_acoustic_balanced_chart_weights",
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


DEFAULT_HIGH_DENSITY_MIN_SPB: float = 2.8
DEFAULT_MIN_32ND_FRAC: float = 0.005


def compute_density_subdiv_chart_weights(
    charts: Sequence[ddcl_datasets.DdclChart],
    *,
    min_density: float = 0.4,
    max_density: float = 2.2,
    density_mult: float = 2.0,
    min_24th_frac: float = 0.05,
    subdiv_24th_mult: float = 2.0,
    min_32nd_frac: float = DEFAULT_MIN_32ND_FRAC,
    subdiv_32nd_mult: float = 1.0,
    high_density_min_spb: float = DEFAULT_HIGH_DENSITY_MIN_SPB,
    high_density_mult: float = 1.0,
) -> np.ndarray:
    """Compute per-chart sampling weights emphasizing low/mid-density, climax, and 24th/32nd-rich charts.

    Upweights charts whose mean step density falls in ``[min_density, max_density]``,
    whose 24th-triplet slot share meets ``min_24th_frac``, and (opt-in, default
    ``1.0``) whose 32nd-note share meets ``min_32nd_frac`` or whose mean density
    reaches ``high_density_min_spb`` climax headroom.

    Args:
        charts: Non-empty sequence of loaded DDCL charts.
        min_density: Inclusive lower steps-per-beat bound (default ``0.4``).
        max_density: Inclusive upper steps-per-beat bound (default ``2.2``).
        density_mult: Multiplicative weight when density is in range (default ``2.0``).
        min_24th_frac: Minimum fraction of steps on 24th-triplet slots
            ``(8, 16, 32, 40)`` to qualify as 24th-rich (default ``0.05``).
        subdiv_24th_mult: Multiplicative weight for 24th-rich charts (default ``2.0``).
        min_32nd_frac: Minimum fraction of steps on 32nd slots ``(6, 18, 30, 42)``
            to qualify as 32nd-rich (default ``0.005``).
        subdiv_32nd_mult: Opt-in multiplicative weight for 32nd-rich charts
            (default ``1.0``, disabled).
        high_density_min_spb: Lower steps-per-beat threshold for climax headroom
            charts (default ``2.8``).
        high_density_mult: Opt-in multiplicative weight for high-density climax
            charts (default ``1.0``, disabled).

    Returns:
        Float64 array of positive sampling weights with shape ``(len(charts),)``.

    Raises:
        ValueError: If ``charts`` is empty or multipliers are not positive finite.
    """
    if not charts:
        raise ValueError("charts must be non-empty")
    for mult_name, mult_val in (
        ("density_mult", density_mult),
        ("subdiv_24th_mult", subdiv_24th_mult),
        ("subdiv_32nd_mult", subdiv_32nd_mult),
        ("high_density_mult", high_density_mult),
    ):
        if not (float(mult_val) > 0.0 and np.isfinite(float(mult_val))):
            raise ValueError(f"{mult_name} must be positive finite, got {mult_val!r}")
    weights = np.ones((len(charts),), dtype=np.float64)
    for idx, chart in enumerate(charts):
        n_beats = max(1, int(chart.n_beats))
        slots = chart.slots[:n_beats]
        total_steps = float(np.sum(slots))
        dens = total_steps / float(n_beats)
        count_24th = float(np.sum(slots[:, constants.INDICES_24TH]))
        frac_24th = count_24th / max(1.0, total_steps)
        count_32nd = float(np.sum(slots[:, constants.INDICES_32ND]))
        frac_32nd = count_32nd / max(1.0, total_steps)
        w = 1.0
        if float(min_density) <= dens <= float(max_density):
            w *= float(density_mult)
        if total_steps > 0.0 and frac_24th >= float(min_24th_frac):
            w *= float(subdiv_24th_mult)
        if (
            float(subdiv_32nd_mult) != 1.0
            and total_steps > 0.0
            and frac_32nd >= float(min_32nd_frac)
        ):
            w *= float(subdiv_32nd_mult)
        if float(high_density_mult) != 1.0 and dens >= float(high_density_min_spb):
            w *= float(high_density_mult)
        weights[idx] = w
    return weights


def compute_acoustic_balanced_chart_weights(
    charts: Sequence[ddcl_datasets.DdclChart],
    *,
    power: float = 0.5,
    temperature: float = acoustic_balance.DEFAULT_ACOUSTIC_TEMPERATURE,
    max_weight_ratio: float = 4.0,
) -> np.ndarray:
    """Compute unsupervised inverse-density acoustic weights for Stage-1 charts.

    Builds one acoustic/style signature per unique song directly from already
    loaded SSL ``beat_audio`` (skipped when lazy to avoid disk thrashing),
    ``transient_features`` (spectral48/stems48), and ``bpm``—with zero human
    genre labels. Deduplicates by ``song_key`` so multi-difficulty songs do not
    double-count their own acoustic density, then broadcasts song weights back
    to all charts of each song.

    Args:
        charts: Non-empty sequence of loaded DDCL charts.
        power: Tempering exponent in ``[0.0, 1.0]`` (default ``0.5``).
        temperature: Positive cosine RBF kernel bandwidth (default ``0.50``).
        max_weight_ratio: Cap on ``max(w) / min(w)`` (default ``4.0``).

    Returns:
        Float64 array of positive sampling weights with mean ``1.0``.

    Raises:
        ValueError: If ``charts`` is empty or weighting params are invalid.
    """
    if not charts:
        raise ValueError("charts must be non-empty")
    song_order: list[str] = []
    song_to_idx: dict[str, int] = {}
    song_sigs: list[np.ndarray] = []
    chart_song_indices: list[int] = []

    for idx, chart in enumerate(charts):
        key = str(getattr(chart, "song_key", "") or f"__chart_{idx}")
        s_idx = song_to_idx.get(key)
        if s_idx is None:
            s_idx = len(song_order)
            song_to_idx[key] = s_idx
            song_order.append(key)
            audio_arr: np.ndarray | None = None
            if not is_lazy_chart(chart):
                raw_audio = getattr(chart, "beat_audio", None)
                if isinstance(raw_audio, np.ndarray) and raw_audio.size > 0:
                    audio_arr = raw_audio
            else:
                sig_key = getattr(chart, "_ssl_signature_audio_key", "")
                sig_suffix = getattr(chart, "_ssl_signature_suffix", "")
                if sig_key and sig_suffix:
                    try:
                        raw_ssl = ddcl_features.load_mert_features(
                            sig_key,
                            cache_suffix=sig_suffix,
                            mmap=True,
                            preserve_fp16=True,
                        )
                        if isinstance(raw_ssl, np.ndarray) and raw_ssl.shape[0] > 0:
                            mm_obj = getattr(raw_ssl, "_mmap", None)
                            if mm_obj is not None and hasattr(mm_obj, "madvise"):
                                with contextlib.suppress(
                                    AttributeError, OSError, ValueError
                                ):
                                    mm_obj.madvise(mmap.MADV_RANDOM)
                            stride = max(1, int(raw_ssl.shape[0]) // 64)
                            sampled = np.asarray(raw_ssl[::stride], dtype=np.float32)
                            if mm_obj is not None and hasattr(mm_obj, "madvise"):
                                with contextlib.suppress(
                                    AttributeError, OSError, ValueError
                                ):
                                    mm_obj.madvise(mmap.MADV_DONTNEED)
                            if sampled.ndim == 3:
                                sampled = sampled.mean(axis=1)
                            if sampled.ndim == 2 and sampled.shape[0] > 0:
                                audio_arr = sampled[np.newaxis, :, :]
                    except (OSError, ValueError):
                        audio_arr = None
            tr_arr = getattr(chart, "transient_features", None)
            if not (isinstance(tr_arr, np.ndarray) and tr_arr.size > 0):
                tr_arr = None
            stream_arr = getattr(chart, "stream", None)
            n_beats = max(1, int(getattr(chart, "n_beats", 0) or 0))
            if (
                isinstance(stream_arr, np.ndarray)
                and stream_arr.ndim == 2
                and stream_arr.shape[0] > 0
                and stream_arr.shape[1] >= 2
            ):
                usable_b = min(n_beats, int(stream_arr.shape[0]))
                med_bpm = float(np.median(stream_arr[:usable_b, 1]))
                bpm_val = med_bpm if np.isfinite(med_bpm) and med_bpm > 0.0 else 120.0
            else:
                bpm_val = float(getattr(chart, "bpm", 120.0) or 120.0)
            song_sigs.append(
                acoustic_balance.extract_song_acoustic_signature(
                    beat_audio=audio_arr,
                    transient_features=tr_arr,
                    bpm=bpm_val,
                )
            )
        chart_song_indices.append(s_idx)

    # Guard against heterogeneous signature widths if mixed charts lack sidecars.
    max_dim = max(int(s.shape[0]) for s in song_sigs)
    emb = np.zeros((len(song_sigs), max_dim), dtype=np.float32)
    for row_i, sig in enumerate(song_sigs):
        emb[row_i, : int(sig.shape[0])] = sig
    song_weights = acoustic_balance.compute_acoustic_density_weights(
        emb,
        power=power,
        temperature=temperature,
        max_weight_ratio=max_weight_ratio,
    )
    out = np.array([song_weights[s_i] for s_i in chart_song_indices], dtype=np.float64)
    return out / max(float(np.mean(out)), 1e-12)
