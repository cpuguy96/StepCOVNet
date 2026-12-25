"""Chart scoring, composite E2E score computation, and guardrail checks."""

from __future__ import annotations

import collections.abc
import contextlib
import contextvars
import dataclasses
import pathlib
from typing import Any

import numpy as np

from stepcovnet.core import peak_pick
from stepcovnet.e2e_eval import (
    flavor_metrics,
    musicality_audio,
    musicality_metrics,
    types,
)
from stepcovnet.onset_events import matching as onset_matching
from stepcovnet.stage2 import constants as selection_constants
from stepcovnet.stage2 import hold_state, playability

INTRO_MAX_BEATS: float = 16.0
CHARTED_INTRO_MAX_FIRST_BEAT: float = 8.0


def max_same_panel_streak(arrow_codes: np.ndarray) -> int:
    """Compute the longest run of consecutive single steps on the same panel.

    Args:
        arrow_codes: 1D array of quaternary arrow codes ``0..255``.

    Returns:
        Maximum consecutive same-panel single-step streak length (``0`` if empty
        or no single-panel steps exist).
    """
    arr = np.asarray(arrow_codes, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        return 0
    clipped = np.clip(arr, 0, selection_constants.N_ARROW_CLASSES - 1)
    digits = selection_constants.ARROW_TO_DIGITS[clipped]
    active = (digits == 1) | (digits == 2)
    counts = np.sum(active, axis=-1)
    single_mask = counts == 1
    if not np.any(single_mask):
        return 0
    panels = np.argmax(active, axis=-1)

    best = 0
    current = 0
    prev_panel = -1
    for is_single, panel in zip(single_mask.tolist(), panels.tolist(), strict=True):
        if not is_single:
            prev_panel = -1
            current = 0
            continue
        if panel == prev_panel:
            current += 1
        else:
            prev_panel = panel
            current = 1
        if current > best:
            best = current
    return best


def jsd_similarity_from_counts(
    pred_counts: np.ndarray,
    true_counts: np.ndarray,
    *,
    eps: float = types.EPS,
) -> float:
    """Compute ``1 - JSD`` similarity between two discrete count histograms.

    Args:
        pred_counts: Predicted histogram bin counts.
        true_counts: Ground-truth histogram bin counts.
        eps: Numerical smoothing constant.

    Returns:
        Similarity score in ``[0.0, 1.0]`` (``1.0`` for identical distributions).
    """
    p_arr = np.asarray(pred_counts, dtype=np.float64)
    q_arr = np.asarray(true_counts, dtype=np.float64)
    p_sum = float(np.sum(p_arr))
    q_sum = float(np.sum(q_arr))
    if p_sum <= 0.0 and q_sum <= 0.0:
        return 1.0
    if p_sum <= 0.0 or q_sum <= 0.0:
        return 0.0
    p = p_arr / p_sum
    q = q_arr / q_sum
    m = 0.5 * (p + q)
    kl_p = float(
        np.sum(np.where(p > 0.0, p * (np.log(p + eps) - np.log(m + eps)), 0.0))
    )
    kl_q = float(
        np.sum(np.where(q > 0.0, q * (np.log(q + eps) - np.log(m + eps)), 0.0))
    )
    return float(np.clip(1.0 - 0.5 * (kl_p + kl_q), 0.0, 1.0))


def match_times_pair(
    pred_times: np.ndarray,
    gt_times: np.ndarray,
    *,
    tolerance_sec: float,
) -> tuple[peak_pick.OnsetMatchCounts, np.ndarray, np.ndarray]:
    """Run bipartite onset matching with empty-array guards."""
    n_pred = int(pred_times.size)
    n_gt = int(gt_times.size)
    if n_pred == 0 or n_gt == 0:
        empty = np.zeros((0,), dtype=np.int32)
        return peak_pick.OnsetMatchCounts(0, n_pred, n_gt), empty, empty

    gt_mask = np.ones((n_gt,), dtype=np.float64)
    res = onset_matching.match_onsets_numpy(
        pred_times,
        gt_times,
        gt_mask,
        tolerance_sec=tolerance_sec,
    )
    n_match = int(res.num_matches[0])
    p_idx = np.asarray(res.matched_pred_indices[0, :n_match], dtype=np.int32)
    g_idx = np.asarray(res.matched_gt_indices[0, :n_match], dtype=np.int32)
    counts = peak_pick.OnsetMatchCounts(
        true_positives=n_match,
        false_positives=n_pred - n_match,
        false_negatives=n_gt - n_match,
    )
    return counts, p_idx, g_idx


def delta_beats_prev(beats: np.ndarray | None) -> np.ndarray | None:
    """Compute clipped beat-delta array matching Stage-2 ``delta_beat_prev``."""
    if beats is None:
        return None
    b_arr = np.asarray(beats, dtype=np.float64).reshape(-1)
    out = np.zeros((b_arr.size,), dtype=np.float32)
    if b_arr.size > 1:
        diffs = np.clip(np.diff(b_arr), 0.0, selection_constants.MAX_DELTA_BEATS)
        out[1:] = diffs.astype(np.float32)
    return out


def binary_f1(tp: int, fp: int, fn: int) -> float:
    """Compute binary F1 from TP/FP/FN counts (``0.0`` when denominator is zero)."""
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0


@dataclasses.dataclass(frozen=True)
class GroundTruthChartStats:
    """Cached ground-truth arrays and summary statistics reused across seeds/sweeps.

    Attributes:
        gt_times_sec: Stable-sorted ground-truth timestamps in seconds.
        gt_arrow_codes: Clipped ground-truth arrow codes aligned with ``gt_times_sec``.
        gt_erg: Precomputed ergonomics dictionary from ``hold_state``.
        gt_choreo: Precomputed choreography dictionary from ``playability``.
        gt_arrow_hist: Precomputed 256-bin float64 arrow histogram.
        gt_kind_hist: Precomputed 6-bin float64 note-kind histogram.
        gt_max_same_panel_streak: Precomputed maximum single-panel streak length.
        gt_fourgram_uniqueness: Precomputed unique 4-gram ratio across non-empty steps.
        gt_spin_count: Precomputed total cyclic 4-panel perimeter spins.
        gt_two_panel_trill_rate: Precomputed ``>= 6``-step 2-panel alternating trill rate.
        gt_first_beat: First ground-truth beat position when ``gt_beats`` is provided.
        gt_intro_times_sec: Ground-truth timestamps strictly before ``INTRO_MAX_BEATS``.
        gt_beats: Sorted read-only beat positions aligned with ``gt_times_sec``.
        gt_musicality: Precomputed reference-free musicality metrics for GT chart.
        gt_musicality_has_audio: Whether ``gt_musicality`` was computed with audio.
    """

    gt_times_sec: np.ndarray
    gt_arrow_codes: np.ndarray
    gt_erg: dict[str, Any]
    gt_choreo: dict[str, Any]
    gt_arrow_hist: np.ndarray
    gt_kind_hist: np.ndarray
    gt_max_same_panel_streak: int
    gt_fourgram_uniqueness: float = 0.0
    gt_spin_count: int = 0
    gt_two_panel_trill_rate: float = 0.0
    gt_first_beat: float | None = None
    gt_intro_times_sec: np.ndarray | None = None
    gt_beats: np.ndarray | None = None
    gt_musicality: musicality_metrics.ChartMusicalityMetrics | None = None
    gt_musicality_has_audio: bool = False


_ACTIVE_GT_STATS_CACHE: contextvars.ContextVar[
    dict[tuple[Any, ...], GroundTruthChartStats] | None
] = contextvars.ContextVar("_ACTIVE_GT_STATS_CACHE", default=None)

_ACTIVE_MUSICALITY_AUDIO_CACHE: contextvars.ContextVar[
    dict[str, musicality_audio.MusicalityAudioFeatures | None] | None
] = contextvars.ContextVar("_ACTIVE_MUSICALITY_AUDIO_CACHE", default=None)

_ACTIVE_MUSICALITY_AUDIO_CACHE_DIR: contextvars.ContextVar[pathlib.Path | None] = (
    contextvars.ContextVar("_ACTIVE_MUSICALITY_AUDIO_CACHE_DIR", default=None)
)


def get_active_gt_stats_cache() -> dict[tuple[Any, ...], GroundTruthChartStats] | None:
    """Return the active scoped GT stats cache, or ``None`` outside a scope."""
    return _ACTIVE_GT_STATS_CACHE.get()


def get_active_musicality_audio_cache() -> (
    dict[str, musicality_audio.MusicalityAudioFeatures | None] | None
):
    """Return the active scoped song-level musicality audio feature cache."""
    return _ACTIVE_MUSICALITY_AUDIO_CACHE.get()


def get_active_musicality_audio_cache_dir() -> pathlib.Path | None:
    """Return the active disk cache directory for song musicality audio features."""
    return _ACTIVE_MUSICALITY_AUDIO_CACHE_DIR.get()


@contextlib.contextmanager
def gt_stats_cache_scope() -> collections.abc.Iterator[
    dict[tuple[Any, ...], GroundTruthChartStats]
]:
    """Bind a per-scope cache of :class:`GroundTruthChartStats` across sweeps/seeds."""
    cache: dict[tuple[Any, ...], GroundTruthChartStats] = {}
    token = _ACTIVE_GT_STATS_CACHE.set(cache)
    try:
        yield cache
    finally:
        _ACTIVE_GT_STATS_CACHE.reset(token)


@contextlib.contextmanager
def musicality_audio_cache_scope(
    *,
    cache_dir: str | pathlib.Path | None = None,
) -> collections.abc.Iterator[
    dict[str, musicality_audio.MusicalityAudioFeatures | None]
]:
    """Bind a per-scope song-level cache of :class:`MusicalityAudioFeatures`."""
    eff_dir = (
        pathlib.Path(cache_dir)
        if cache_dir is not None
        else _ACTIVE_MUSICALITY_AUDIO_CACHE_DIR.get()
    )
    cache: dict[str, musicality_audio.MusicalityAudioFeatures | None] = {}
    token = _ACTIVE_MUSICALITY_AUDIO_CACHE.set(cache)
    dir_token = _ACTIVE_MUSICALITY_AUDIO_CACHE_DIR.set(eff_dir)
    try:
        yield cache
    finally:
        _ACTIVE_MUSICALITY_AUDIO_CACHE_DIR.reset(dir_token)
        _ACTIVE_MUSICALITY_AUDIO_CACHE.reset(token)


def precompute_gt_chart_stats(
    gt_times_sec: np.ndarray,
    gt_arrow_codes: np.ndarray,
    *,
    gt_beats: np.ndarray | None = None,
    audio_features: musicality_audio.MusicalityAudioFeatures | None = None,
) -> GroundTruthChartStats:
    """Precompute ground-truth chart stats once for reuse across candidates and seeds."""
    g_times = np.asarray(gt_times_sec, dtype=np.float64).reshape(-1)
    g_codes = np.asarray(gt_arrow_codes, dtype=np.int64).reshape(-1)
    if g_times.size != g_codes.size:
        raise ValueError(
            f"gt_times_sec ({g_times.size}) and gt_arrow_codes ({g_codes.size}) length mismatch"
        )
    g_beats = (
        np.asarray(gt_beats, dtype=np.float64).reshape(-1)
        if gt_beats is not None
        else None
    )
    if g_beats is not None and g_beats.size != g_times.size:
        raise ValueError(
            f"gt_beats ({g_beats.size}) and gt_times_sec ({g_times.size}) length mismatch"
        )
    if g_times.size > 1 and (
        not bool(np.all(np.isfinite(g_times))) or bool(np.any(np.diff(g_times) < 0.0))
    ):
        g_order = np.argsort(g_times, kind="stable")
        g_times = g_times[g_order]
        g_codes = g_codes[g_order]
        if g_beats is not None:
            g_beats = g_beats[g_order]
    g_codes = np.clip(g_codes, 0, selection_constants.N_ARROW_CLASSES - 1)
    g_erg = hold_state.compute_sequence_ergonomics(g_codes, delta_beats_prev(g_beats))
    g_choreo = playability.analyze_choreography(g_codes, beats=g_beats, times=g_times)
    g_arrow_hist = np.bincount(
        g_codes, minlength=selection_constants.N_ARROW_CLASSES
    ).astype(np.float64)
    g_kind_hist = np.bincount(
        selection_constants.ARROW_TO_NOTE_KIND[g_codes],
        minlength=selection_constants.N_NOTE_KINDS,
    ).astype(np.float64)
    g_arrow_hist.setflags(write=False)
    g_kind_hist.setflags(write=False)
    gt_first_beat: float | None = None
    gt_intro_times: np.ndarray | None = None
    if g_beats is not None and g_beats.size > 0:
        valid_gb = np.isfinite(g_beats)
        if np.any(valid_gb):
            gt_first_beat = float(np.min(g_beats[valid_gb]))
            gt_intro_times = g_times[valid_gb & (g_beats < INTRO_MAX_BEATS)].copy()
            gt_intro_times.setflags(write=False)
    g_spans = musicality_metrics.extract_hold_spans_from_codes(g_codes, g_times)
    g_mus = musicality_metrics.compute_chart_musicality_metrics(
        g_codes,
        g_times,
        beats=g_beats,
        hold_spans=g_spans,
        audio_features=audio_features,
    )
    g_beats_ro: np.ndarray | None = None
    if g_beats is not None:
        g_beats_ro = g_beats.copy()
        g_beats_ro.setflags(write=False)
    return GroundTruthChartStats(
        gt_times_sec=g_times,
        gt_arrow_codes=g_codes,
        gt_erg=g_erg,
        gt_choreo=g_choreo,
        gt_arrow_hist=g_arrow_hist,
        gt_kind_hist=g_kind_hist,
        gt_max_same_panel_streak=max_same_panel_streak(g_codes),
        gt_fourgram_uniqueness=flavor_metrics.fourgram_uniqueness(g_codes),
        gt_spin_count=flavor_metrics.count_spins(g_codes, g_times),
        gt_two_panel_trill_rate=flavor_metrics.two_panel_trill_rate(g_codes),
        gt_first_beat=gt_first_beat,
        gt_intro_times_sec=gt_intro_times,
        gt_beats=g_beats_ro,
        gt_musicality=g_mus,
        gt_musicality_has_audio=audio_features is not None,
    )


def score_generated_chart(
    pred_times_sec: np.ndarray,
    pred_arrow_codes: np.ndarray,
    gt_times_sec: np.ndarray,
    gt_arrow_codes: np.ndarray,
    *,
    pred_beats: np.ndarray | None = None,
    gt_beats: np.ndarray | None = None,
    gt_stats: GroundTruthChartStats | None = None,
    audio_features: musicality_audio.MusicalityAudioFeatures | None = None,
) -> dict[str, Any]:
    """Score one generated chart against ground truth across timing, alignment, and playability.

    Args:
        pred_times_sec: Predicted step timestamps in seconds.
        pred_arrow_codes: Predicted arrow codes ``0..255`` aligned with ``pred_times_sec``.
        gt_times_sec: Ground-truth step timestamps in seconds.
        gt_arrow_codes: Ground-truth arrow codes ``0..255`` aligned with ``gt_times_sec``.
        pred_beats: Optional predicted beat positions aligned with ``pred_times_sec``.
        gt_beats: Optional ground-truth beat positions aligned with ``gt_times_sec``.
        gt_stats: Optional precomputed :class:`GroundTruthChartStats` to skip
            recomputing ground-truth ergonomics, choreography, and histograms.
        audio_features: Optional precomputed song-level
            :class:`musicality_audio.MusicalityAudioFeatures` for reference-free
            audio-coupled musicality metrics.

    Returns:
        Dictionary of chart-level timing counts, matched musical alignment counts,
        playability metrics, and arrow/note-kind histograms.

    Raises:
        ValueError: If predicted or ground-truth timestamp and code lengths differ.
    """
    p_times = np.asarray(pred_times_sec, dtype=np.float64).reshape(-1)
    p_codes = np.asarray(pred_arrow_codes, dtype=np.int64).reshape(-1)
    if p_times.size != p_codes.size:
        raise ValueError(
            f"pred_times_sec ({p_times.size}) and pred_arrow_codes ({p_codes.size}) length mismatch"
        )
    p_beats_arr = (
        np.asarray(pred_beats, dtype=np.float64).reshape(-1)
        if pred_beats is not None
        else None
    )
    if p_beats_arr is not None and p_beats_arr.size != p_times.size:
        raise ValueError(
            f"pred_beats ({p_beats_arr.size}) and pred_times_sec ({p_times.size}) length mismatch"
        )
    if p_times.size > 1 and (
        not bool(np.all(np.isfinite(p_times))) or bool(np.any(np.diff(p_times) < 0.0))
    ):
        p_order = np.argsort(p_times, kind="stable")
        p_times = p_times[p_order]
        p_codes = p_codes[p_order]
        if p_beats_arr is not None:
            p_beats_arr = p_beats_arr[p_order]
    pred_beats = p_beats_arr
    p_codes = np.clip(p_codes, 0, selection_constants.N_ARROW_CLASSES - 1)

    if gt_stats is None:
        gt_stats = precompute_gt_chart_stats(
            gt_times_sec,
            gt_arrow_codes,
            gt_beats=gt_beats,
            audio_features=audio_features,
        )
    g_times = gt_stats.gt_times_sec
    g_codes = gt_stats.gt_arrow_codes
    g_erg = gt_stats.gt_erg
    g_choreo = gt_stats.gt_choreo
    g_arrow_hist = gt_stats.gt_arrow_hist
    g_kind_hist = gt_stats.gt_kind_hist
    g_max_streak = gt_stats.gt_max_same_panel_streak

    cnt20, p_idx20, g_idx20 = match_times_pair(p_times, g_times, tolerance_sec=0.020)
    cnt50, _p_idx50, _g_idx50 = match_times_pair(p_times, g_times, tolerance_sec=0.050)

    has_charted_intro = bool(
        gt_stats.gt_first_beat is not None
        and gt_stats.gt_first_beat < CHARTED_INTRO_MAX_FIRST_BEAT
    )
    if gt_stats.gt_intro_times_sec is not None:
        if p_beats_arr is not None:
            p_intro_times = p_times[
                np.isfinite(p_beats_arr) & (p_beats_arr < INTRO_MAX_BEATS)
            ]
        else:
            p_intro_times = np.empty(0, dtype=np.float64)
        intro_cnt20, _, _ = match_times_pair(
            p_intro_times, gt_stats.gt_intro_times_sec, tolerance_sec=0.020
        )
    else:
        intro_cnt20 = peak_pick.OnsetMatchCounts(0, 0, 0)

    n_matched = int(p_idx20.size)
    if n_matched > 0:
        mp = p_codes[p_idx20]
        mg = g_codes[g_idx20]
        kind_matches = int(
            np.sum(
                selection_constants.ARROW_TO_NOTE_KIND[mp]
                == selection_constants.ARROW_TO_NOTE_KIND[mg]
            )
        )
        exact_matches = int(np.sum(mp == mg))
        k4_matches = int(
            max(
                np.sum(selection_constants.MIRROR_TABLES[m, mp] == mg)
                for m in selection_constants.MIRROR_MODES
            )
        )
        p_hs = selection_constants.IS_HOLD_START_CLASS[mp]
        g_hs = selection_constants.IS_HOLD_START_CLASS[mg]
        hold_tp = int(np.sum(p_hs & g_hs))
        hold_fp = int(np.sum(p_hs & (~g_hs)))
        hold_fn = int(np.sum((~p_hs) & g_hs))

        p_jmp = selection_constants.IS_JUMP_CLASS[mp]
        g_jmp = selection_constants.IS_JUMP_CLASS[mg]
        jump_tp = int(np.sum(p_jmp & g_jmp))
        jump_fp = int(np.sum(p_jmp & (~g_jmp)))
        jump_fn = int(np.sum((~p_jmp) & g_jmp))
    else:
        kind_matches = 0
        exact_matches = 0
        k4_matches = 0
        hold_tp = hold_fp = hold_fn = 0
        jump_tp = jump_fp = jump_fn = 0

    p_erg = hold_state.compute_sequence_ergonomics(
        p_codes, delta_beats_prev(pred_beats)
    )
    p_choreo = playability.analyze_choreography(
        p_codes, beats=pred_beats, times=p_times
    )

    p_spans = musicality_metrics.extract_hold_spans_from_codes(p_codes, p_times)
    p_mus = musicality_metrics.compute_chart_musicality_metrics(
        p_codes,
        p_times,
        beats=pred_beats,
        hold_spans=p_spans,
        audio_features=audio_features,
    )
    if gt_stats.gt_musicality is None or (
        audio_features is not None and not gt_stats.gt_musicality_has_audio
    ):
        g_spans = musicality_metrics.extract_hold_spans_from_codes(g_codes, g_times)
        g_mus_beats = gt_stats.gt_beats if gt_stats.gt_beats is not None else gt_beats
        g_mus = musicality_metrics.compute_chart_musicality_metrics(
            g_codes,
            g_times,
            beats=g_mus_beats,
            hold_spans=g_spans,
            audio_features=audio_features,
        )
    else:
        g_mus = gt_stats.gt_musicality

    p_arrow_hist = np.bincount(
        p_codes, minlength=selection_constants.N_ARROW_CLASSES
    ).astype(np.float64)
    p_kind_hist = np.bincount(
        selection_constants.ARROW_TO_NOTE_KIND[p_codes],
        minlength=selection_constants.N_NOTE_KINDS,
    ).astype(np.float64)

    return {
        "n_pred_steps": int(p_codes.size),
        "n_gt_steps": int(g_codes.size),
        "tp_20ms": cnt20.true_positives,
        "fp_20ms": cnt20.false_positives,
        "fn_20ms": cnt20.false_negatives,
        "ev_f1_20ms": cnt20.f_score,
        "tp_50ms": cnt50.true_positives,
        "fp_50ms": cnt50.false_positives,
        "fn_50ms": cnt50.false_negatives,
        "ev_f1_50ms": cnt50.f_score,
        "n_matched_20ms": n_matched,
        "matched_note_kind_correct": kind_matches,
        "matched_exact_arrow_correct": exact_matches,
        "matched_k4_arrow_correct": k4_matches,
        "matched_note_kind_acc": (kind_matches / n_matched) if n_matched > 0 else 0.0,
        "matched_exact_arrow_acc": (exact_matches / n_matched)
        if n_matched > 0
        else 0.0,
        "matched_k4_arrow_acc": (k4_matches / n_matched) if n_matched > 0 else 0.0,
        "matched_hold_tp": hold_tp,
        "matched_hold_fp": hold_fp,
        "matched_hold_fn": hold_fn,
        "matched_hold_f1": binary_f1(hold_tp, hold_fp, hold_fn),
        "matched_jump_tp": jump_tp,
        "matched_jump_fp": jump_fp,
        "matched_jump_fn": jump_fn,
        "matched_jump_f1": binary_f1(jump_tp, jump_fp, jump_fn),
        "n_violations": int(round(float(p_erg["n_violations"]))),
        "hard_validity": float(p_erg["hard_validity"]),
        "hold_start_rate": float(p_erg["hold_start_rate"]),
        "gt_hold_start_rate": float(g_erg["hold_start_rate"]),
        "jump_rate": float(p_erg["jump_rate"]),
        "gt_jump_rate": float(g_erg["jump_rate"]),
        "fast_jack_rate": float(p_erg["fast_jack_rate"]),
        "gt_fast_jack_rate": float(g_erg["fast_jack_rate"]),
        "panel_entropy": float(p_erg["panel_entropy"]),
        "gt_panel_entropy": float(g_erg["panel_entropy"]),
        "doublestep_rate": float(p_choreo["doublestep_rate"]),
        "gt_doublestep_rate": float(g_choreo["doublestep_rate"]),
        "crossover_rate": float(p_choreo["crossover_rate"]),
        "gt_crossover_rate": float(g_choreo["crossover_rate"]),
        "jack_rate": float(p_choreo["jack_rate"]),
        "gt_jack_rate": float(g_choreo["jack_rate"]),
        "candle_rate": float(p_choreo["candle_rate"]),
        "gt_candle_rate": float(g_choreo["candle_rate"]),
        "extreme_twist_rate": float(p_choreo["extreme_twist_rate"]),
        "gt_extreme_twist_rate": float(g_choreo["extreme_twist_rate"]),
        "footswitch_rate": float(p_choreo["footswitch_rate"]),
        "gt_footswitch_rate": float(g_choreo["footswitch_rate"]),
        "fourgram_uniqueness": flavor_metrics.fourgram_uniqueness(p_codes),
        "gt_fourgram_uniqueness": float(gt_stats.gt_fourgram_uniqueness),
        "two_panel_trill_rate": flavor_metrics.two_panel_trill_rate(p_codes),
        "gt_two_panel_trill_rate": float(gt_stats.gt_two_panel_trill_rate),
        "has_charted_intro": has_charted_intro,
        "intro_tp_20ms": intro_cnt20.true_positives,
        "intro_fp_20ms": intro_cnt20.false_positives,
        "intro_fn_20ms": intro_cnt20.false_negatives,
        "intro_ev_f1_20ms": intro_cnt20.f_score,
        "spin_count": flavor_metrics.count_spins(p_codes, p_times),
        "gt_spin_count": int(gt_stats.gt_spin_count),
        "max_same_panel_streak": max_same_panel_streak(p_codes),
        "gt_max_same_panel_streak": g_max_streak,
        "arrow_dist_match": jsd_similarity_from_counts(p_arrow_hist, g_arrow_hist),
        "note_kind_dist_match": jsd_similarity_from_counts(p_kind_hist, g_kind_hist),
        **{
            field: getattr(p_mus, field)
            for field in musicality_metrics.MUSICALITY_METRIC_FIELDS
        },
        **{
            f"gt_{field}": getattr(g_mus, field)
            for field in musicality_metrics.MUSICALITY_METRIC_FIELDS
        },
        "pred_arrow_hist": p_arrow_hist,
        "gt_arrow_hist": g_arrow_hist,
        "pred_kind_hist": p_kind_hist,
        "gt_kind_hist": g_kind_hist,
    }


def compute_pack_monotonicity(
    song_chart_counts: collections.abc.Mapping[
        str, collections.abc.Sequence[tuple[int, float, int]]
    ],
) -> dict[str, float | int]:
    """Measure how often predicted step counts scale monotonically with difficulty.

    Args:
        song_chart_counts: Mapping from ``song_key`` to sequences of
            ``(meter, target_density, n_pred_steps)`` per chart.

    Returns:
        Dictionary containing ``n_pairs``, ``n_monotonic``, and
        ``pack_monotonicity_rate``.
    """
    n_pairs = 0
    n_monotonic = 0
    for entries in song_chart_counts.values():
        if len(entries) < 2:
            continue
        ordered = sorted(entries, key=lambda item: (int(item[0]), float(item[1])))
        for idx in range(len(ordered) - 1):
            meter_a, dens_a, count_a = ordered[idx]
            meter_b, dens_b, count_b = ordered[idx + 1]
            if int(meter_a) < int(meter_b) or float(dens_a) < float(dens_b):
                n_pairs += 1
                if int(count_a) <= int(count_b):
                    n_monotonic += 1
    rate = float(n_monotonic / n_pairs) if n_pairs > 0 else 1.0
    return {
        "n_pairs": n_pairs,
        "n_monotonic": n_monotonic,
        "pack_monotonicity_rate": rate,
    }


def compute_e2e_score(summary: collections.abc.Mapping[str, Any]) -> dict[str, Any]:
    """Compute composite E2E score and hard guardrail verdicts from summary metrics.

    Args:
        summary: Pooled mode summary dictionary containing timing, alignment,
            ergonomics, density ratio, and pack monotonicity metrics.

    Returns:
        Dictionary of derived composite sub-scores, ``e2e_score``,
        ``guardrails_pass``, and ``guardrail_failures``.
    """
    ev_f1_20 = float(summary.get("ev_f1_20ms", 0.0))
    matched_kind_acc = float(summary.get("matched_note_kind_acc", 0.0))
    kind_dist = float(summary.get("note_kind_dist_match", 0.0))
    arrow_dist = float(summary.get("arrow_dist_match", 0.0))
    density_ratio = float(summary.get("density_ratio", 0.0))

    density_abs_err = abs(density_ratio - 1.0)
    density_cal = max(0.0, 1.0 - min(1.0, density_abs_err))

    hold_diff = abs(
        float(summary.get("hold_start_rate", 0.0))
        - float(summary.get("gt_hold_start_rate", 0.0))
    )
    jump_diff = abs(
        float(summary.get("jump_rate", 0.0)) - float(summary.get("gt_jump_rate", 0.0))
    )
    cross_diff = abs(
        float(summary.get("crossover_rate", 0.0))
        - float(summary.get("gt_crossover_rate", 0.0))
    )
    jack_diff = abs(
        float(summary.get("jack_rate", 0.0)) - float(summary.get("gt_jack_rate", 0.0))
    )
    dbl_diff = abs(
        float(summary.get("doublestep_rate", 0.0))
        - float(summary.get("gt_doublestep_rate", 0.0))
    )
    ent_diff = abs(
        float(summary.get("panel_entropy", 0.0))
        - float(summary.get("gt_panel_entropy", 0.0))
    )
    ergonomic_style_l1 = (
        hold_diff + jump_diff + cross_diff + jack_diff + dbl_diff + ent_diff
    ) / 6.0
    style_match = max(0.0, 1.0 - ergonomic_style_l1)

    alignment_quality = 0.5 * matched_kind_acc + 0.5 * kind_dist
    playability_quality = 0.5 * arrow_dist + 0.5 * style_match
    e2e_score = (
        types.WEIGHT_TIMING * ev_f1_20
        + types.WEIGHT_ALIGNMENT * alignment_quality
        + types.WEIGHT_PLAYABILITY * playability_quality
        + types.WEIGHT_DENSITY * density_cal
    )

    failures: list[str] = []
    n_violations = int(summary.get("n_violations", 0))
    if n_violations > 0:
        failures.append("violations")

    doublestep_rate = float(summary.get("doublestep_rate", 0.0))
    gt_doublestep_rate = float(summary.get("gt_doublestep_rate", 0.0))
    if doublestep_rate > max(types.MAX_DOUBLESTEP_RATE_FLOOR, 2.0 * gt_doublestep_rate):
        failures.append("doublestep")

    fast_jack_rate = float(summary.get("fast_jack_rate", 0.0))
    gt_fast_jack_rate = float(summary.get("gt_fast_jack_rate", 0.0))
    if fast_jack_rate > max(types.MAX_FAST_JACK_RATE_FLOOR, 2.5 * gt_fast_jack_rate):
        failures.append("fast_jack")

    crossover_rate = float(summary.get("crossover_rate", 0.0))
    gt_crossover_rate = float(summary.get("gt_crossover_rate", 0.0))
    if crossover_rate > max(
        types.MAX_CROSSOVER_RATE_FLOOR,
        types.MAX_CROSSOVER_GT_RATIO * gt_crossover_rate,
    ):
        failures.append("crossover")

    candle_rate = float(summary.get("candle_rate", 0.0))
    gt_candle_rate = float(summary.get("gt_candle_rate", 0.0))
    if candle_rate > max(
        types.MAX_CANDLE_RATE_FLOOR,
        types.MAX_CANDLE_GT_RATIO * gt_candle_rate,
    ):
        failures.append("candle")

    if arrow_dist < types.MIN_ARROW_DIST_MATCH:
        failures.append("arrow_dist")

    panel_entropy = float(summary.get("panel_entropy", 0.0))
    if panel_entropy < types.MIN_PANEL_ENTROPY:
        failures.append("panel_entropy")

    streak = int(summary.get("max_same_panel_streak", 0))
    gt_streak = int(summary.get("gt_max_same_panel_streak", 0))
    if streak > max(types.MAX_SAME_PANEL_STREAK, gt_streak):
        failures.append("streak")

    n_mono_pairs = int(summary.get("n_monotonicity_pairs", 0))
    pack_mono = float(summary.get("pack_monotonicity_rate", 1.0))
    if n_mono_pairs > 0 and pack_mono < types.MIN_PACK_MONOTONICITY:
        failures.append("monotonicity")

    sm_collisions = int(summary.get("sm_tick_collisions", 0))
    if sm_collisions > 0:
        failures.append("sm_collisions")

    return {
        "density_abs_err": float(density_abs_err),
        "density_cal": float(density_cal),
        "ergonomic_style_l1": float(ergonomic_style_l1),
        "style_match": float(style_match),
        "alignment_quality": float(alignment_quality),
        "playability_quality": float(playability_quality),
        "e2e_score": float(e2e_score),
        "guardrails_pass": len(failures) == 0,
        "guardrail_failures": failures,
    }


__all__ = [
    "CHARTED_INTRO_MAX_FIRST_BEAT",
    "INTRO_MAX_BEATS",
    "GroundTruthChartStats",
    "binary_f1",
    "compute_e2e_score",
    "compute_pack_monotonicity",
    "delta_beats_prev",
    "get_active_gt_stats_cache",
    "get_active_musicality_audio_cache",
    "get_active_musicality_audio_cache_dir",
    "gt_stats_cache_scope",
    "jsd_similarity_from_counts",
    "match_times_pair",
    "max_same_panel_streak",
    "musicality_audio_cache_scope",
    "precompute_gt_chart_stats",
    "score_generated_chart",
]
