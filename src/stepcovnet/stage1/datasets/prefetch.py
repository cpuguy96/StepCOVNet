"""Lazy song-cache warming, prefetch worker sizing, and chart sampling weights."""

from __future__ import annotations

import contextlib
import math
import mmap
import os
from collections.abc import Mapping, Sequence

import numpy as np

from stepcovnet.dataset_prep import acoustic_balance
from stepcovnet.slot48 import dataset_cache as ddcl_dataset_cache
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.slot48 import features as ddcl_features
from stepcovnet.stage1 import constants

__all__ = [
    "apply_source_max_weight_caps",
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


def _sample_lazy_transient_features(
    chart: ddcl_datasets.DdclChart,
    *,
    max_samples: int = 64,
) -> np.ndarray | None:
    """Sample strided beats from lazy transient sidecars without full-song load."""
    _, _, source_paths = ddcl_dataset_cache.extract_lazy_transient_meta(chart)
    if not source_paths:
        return None
    sampled_parts: list[np.ndarray] = []
    target_beats = 0
    try:
        for path in source_paths:
            mm = np.load(path, mmap_mode="r", allow_pickle=False)
            mm_obj = getattr(mm, "_mmap", None)
            try:
                if mm_obj is not None and hasattr(mm_obj, "madvise"):
                    with contextlib.suppress(AttributeError, OSError, ValueError):
                        mm_obj.madvise(mmap.MADV_RANDOM)
                if mm.ndim != 3 or mm.shape[0] <= 0:
                    continue
                if target_beats == 0:
                    stride = max(1, int(mm.shape[0]) // max_samples)
                    sampled = np.asarray(mm[::stride], dtype=np.float32)
                    target_beats = int(sampled.shape[0])
                else:
                    stride = max(1, int(mm.shape[0]) // max_samples)
                    raw_part = np.asarray(mm[::stride], dtype=np.float32)
                    sampled = ddcl_dataset_cache.slice_or_pad_transient(
                        raw_part, target_beats
                    )
                sampled_parts.append(sampled)
            finally:
                if mm_obj is not None and hasattr(mm_obj, "madvise"):
                    with contextlib.suppress(AttributeError, OSError, ValueError):
                        mm_obj.madvise(mmap.MADV_DONTNEED)
                del mm
                ddcl_dataset_cache.advise_file_dontneed(path)
    except (OSError, ValueError):
        return None
    if not sampled_parts:
        return None
    if len(sampled_parts) == 1:
        return sampled_parts[0]
    return np.concatenate(sampled_parts, axis=-1)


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
            if ddcl_dataset_cache.is_lazy_transient_chart(chart):
                tr_arr = _sample_lazy_transient_features(chart)
            else:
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


def apply_source_max_weight_caps(
    charts: Sequence[ddcl_datasets.DdclChart],
    base_weights: np.ndarray | None,
    source_max_weight_frac: Mapping[str, float],
) -> np.ndarray:
    """Cap per-corpus total sampling weight fractions via exact water-filling.

    Preserves all relative within-corpus weights (e.g. from density or
    acoustic balancing) and proportional ratios across uncapped corpora while
    guaranteeing each named corpus ``s`` contributes at most
    ``source_max_weight_frac[s]`` of total sampling weight.

    Args:
        charts: Non-empty sequence of loaded DDCL charts with ``source_name``.
        base_weights: Optional 1D non-negative per-chart weights (``None``
            starts from uniform ``1.0`` weights).
        source_max_weight_frac: Mapping from corpus ``source_name`` (e.g.
            ``"multigenre_v2"``) to max fraction in ``(0.0, 1.0]``.

    Returns:
        Float64 array of capped non-negative sampling weights with shape
        ``(len(charts),)`` preserving the original total weight sum.

    Raises:
        ValueError: If ``charts`` is empty, ``base_weights`` is invalid, cap
            values are outside ``(0.0, 1.0]``, or active caps are infeasible
            (cannot satisfy ``sum(caps) >= 1.0`` when covering all weight).
    """
    if not charts:
        raise ValueError("charts must be non-empty")
    if base_weights is None:
        weights = np.ones((len(charts),), dtype=np.float64)
    else:
        weights = np.asarray(base_weights, dtype=np.float64).copy()
        if weights.ndim != 1 or len(weights) != len(charts):
            raise ValueError(
                f"base_weights must be 1D with length {len(charts)}, "
                f"got shape {weights.shape}"
            )
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("base_weights must be finite and non-negative")
    total_orig = float(weights.sum())
    if total_orig <= 0.0:
        raise ValueError("base_weights must have positive sum")
    if not source_max_weight_frac:
        return weights

    norm_caps: dict[str, float] = {}
    for raw_k, raw_v in source_max_weight_frac.items():
        key = str(raw_k).strip()
        if isinstance(raw_v, bool):
            raise ValueError(
                f"source_max_weight_frac[{raw_k!r}] must be a non-empty key with "
                f"finite fraction in (0.0, 1.0], got {raw_v!r}"
            )
        val = float(raw_v)
        if not key or not math.isfinite(val) or not (0.0 < val <= 1.0):
            raise ValueError(
                f"source_max_weight_frac[{raw_k!r}] must be a non-empty key with "
                f"finite fraction in (0.0, 1.0], got {raw_v!r}"
            )
        norm_caps[key] = val

    group_indices: dict[str, list[int]] = {}
    for idx, ch in enumerate(charts):
        src = str(getattr(ch, "source_name", "") or "")
        group_indices.setdefault(src, []).append(idx)

    group_w: dict[str, float] = {
        src: float(weights[idxs].sum()) for src, idxs in group_indices.items()
    }
    present_groups = [src for src, w in group_w.items() if w > 0.0]
    if all(src in norm_caps for src in present_groups):
        cap_sum = sum(norm_caps[src] for src in present_groups)
        if cap_sum + 1e-12 < 1.0:
            raise ValueError(
                "Infeasible source_max_weight_frac: sum of caps over active "
                f"corpora is {cap_sum:.4f} < 1.0"
            )

    frozen: dict[str, float] = {}
    for _ in range(len(norm_caps)):
        free_mass = max(0.0, 1.0 - sum(frozen.values()))
        free_groups = [src for src in present_groups if src not in frozen]
        free_total = sum(group_w[src] for src in free_groups)
        newly_frozen = [
            src
            for src in free_groups
            if src in norm_caps
            and (free_mass * group_w[src] / free_total) > norm_caps[src] + 1e-12
        ]
        if not newly_frozen:
            break
        for src in newly_frozen:
            frozen[src] = norm_caps[src]

    free_mass = max(0.0, 1.0 - sum(frozen.values()))
    free_groups = [src for src in present_groups if src not in frozen]
    free_total = sum(group_w[src] for src in free_groups)

    out = weights.copy()
    for src in present_groups:
        target_frac = (
            frozen[src]
            if src in frozen
            else (free_mass * group_w[src] / free_total if free_total > 0.0 else 0.0)
        )
        scale = (target_frac * total_orig) / group_w[src]
        idxs = group_indices[src]
        out[idxs] = weights[idxs] * scale
    return out
