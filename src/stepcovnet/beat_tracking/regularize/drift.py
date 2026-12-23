"""Sustained local tempo-drift detection for beat-grid regularization."""

from __future__ import annotations

import collections.abc

import numpy as np

from stepcovnet.beat_tracking import beat_grid as beat_grid_mod

SUSTAINED_DRIFT_TOL_SEC: float = 0.055
SUSTAINED_DRIFT_MIN_BEATS: int = 6
SMOOTH_DRIFT_MAX_STEP_FRAC: float = 0.35

MIN_RAMP_BEATS: int = 6
MAX_RAMP_WINDOW_BEATS: int = 20
MAX_RAMP_STEP_FRAC: float = 0.30
MIN_RAMP_STEP_SEC: float = 0.005
MIN_RAMP_SAME_SIGN_FRAC: float = 0.72
MIN_RAMP_AVG_REL_IBI: float = 0.030
MIN_RAMP_CUM_DRIFT_SEC: float = 0.100
PAUSE_IBI_RATIO: float = 1.65
POST_RAMP_PHASE_SHIFT_SEC: float = 0.070
POST_RAMP_MAX_IQR_SEC: float = 0.050
OFFBEAT_RESID_MAX_FRAC: float = 0.42
DRIFT_SPAN_MERGE_GAP_BEATS: int = 6

__all__ = [
    "DRIFT_SPAN_MERGE_GAP_BEATS",
    "MAX_RAMP_STEP_FRAC",
    "MAX_RAMP_WINDOW_BEATS",
    "MIN_RAMP_AVG_REL_IBI",
    "MIN_RAMP_BEATS",
    "MIN_RAMP_CUM_DRIFT_SEC",
    "MIN_RAMP_SAME_SIGN_FRAC",
    "MIN_RAMP_STEP_SEC",
    "OFFBEAT_RESID_MAX_FRAC",
    "PAUSE_IBI_RATIO",
    "POST_RAMP_MAX_IQR_SEC",
    "POST_RAMP_PHASE_SHIFT_SEC",
    "SMOOTH_DRIFT_MAX_STEP_FRAC",
    "SUSTAINED_DRIFT_MIN_BEATS",
    "SUSTAINED_DRIFT_TOL_SEC",
    "find_corroborated_tempo_drift_spans",
    "has_sustained_local_drift",
    "regularize_around_drift_spans",
    "split_sections_around_drift_spans",
]


def has_sustained_local_drift(
    signed_residuals_sec: np.ndarray,
    *,
    drift_tol_sec: float = SUSTAINED_DRIFT_TOL_SEC,
    min_run_beats: int = SUSTAINED_DRIFT_MIN_BEATS,
    ibi_sec: float | None = None,
) -> bool:
    """Return True when residuals show ``>= min_run_beats`` sustained drift beats.

    Counts consecutive beats with ``abs(r) > drift_tol_sec`` that keep the same
    sign, or cross the ``±0.5 * ibi_sec`` wrap boundary smoothly in the same
    direction (``abs(wrap(r[i] - r[i-1])) <= 0.35 * ibi_sec``). Unlike
    ``np.unwrap``, a single spurious half-beat cannot latch onto subsequent
    inlier beats.

    Args:
        signed_residuals_sec: 1-D signed residuals (seconds) relative to a
            reference lattice.
        drift_tol_sec: Minimum absolute residual (seconds) to count as drifted.
        min_run_beats: Minimum consecutive drifted beats required.
        ibi_sec: Optional inter-beat interval (seconds) enabling smooth wrap
            continuity across ``±0.5 * ibi_sec``.

    Raises:
        ValueError: If ``min_run_beats < 1``.
    """
    req = int(min_run_beats)
    if req < 1:
        raise ValueError(f"min_run_beats must be >= 1, got {min_run_beats}")
    resid = np.asarray(signed_residuals_sec, dtype=np.float64).reshape(-1)
    if resid.size < req:
        return False
    ibi = float(ibi_sec) if ibi_sec is not None and float(ibi_sec) > 0.0 else 0.0
    max_smooth_step = SMOOTH_DRIFT_MAX_STEP_FRAC * ibi
    tol = float(drift_tol_sec)
    run_len = 0
    run_sign = 0
    prev_val = 0.0
    for val in resid:
        val_f = float(val)
        if not (abs(val_f) > tol):
            run_len = 0
            run_sign = 0
            prev_val = val_f
            continue
        cur_sign = 1 if val_f > 0.0 else -1
        if run_len == 0:
            run_len = 1
            run_sign = cur_sign
        elif cur_sign == run_sign:
            run_len += 1
        elif ibi > 0.0:
            step = ((val_f - prev_val) + 0.5 * ibi) % ibi - 0.5 * ibi
            if abs(step) <= max_smooth_step and step * float(run_sign) > 0.0:
                run_len += 1
            else:
                run_len = 1
            run_sign = cur_sign
        else:
            run_len = 1
            run_sign = cur_sign
        prev_val = val_f
        if run_len >= req:
            return True
    return False


def find_corroborated_tempo_drift_spans(
    bt: np.ndarray,
    ibi_sec: float,
    anchor_t: float,
    *,
    drift_tol_sec: float = SUSTAINED_DRIFT_TOL_SEC,
    min_ramp_beats: int = MIN_RAMP_BEATS,
) -> list[tuple[int, int]]:
    """Find beat-index spans of genuine ritardandos or accelerandos on ``bt``.

    Detects smooth monotonic tempo ramps relative to ``ibi_sec`` (excluding
    instantaneous half-beat offbeat flips and transient single-beat glitches)
    that are corroborated by either an adjacent pause/slowdown or a sustained
    non-offbeat post-ramp phase shift.

    Args:
        bt: Strictly increasing 1-D beat timestamps in seconds.
        ibi_sec: Reference global inter-beat interval in seconds.
        anchor_t: Reference global lattice anchor timestamp in seconds.
        drift_tol_sec: Residual threshold (seconds) used to check pre-ramp
            phase stability for phase-shift corroboration.
        min_ramp_beats: Minimum consecutive smooth beats required for a ramp.

    Returns:
        Sorted, merged list of half-open ``(start_idx, end_idx)`` beat slices
        covering corroborated local tempo-drift spans.

    Raises:
        ValueError: If ``min_ramp_beats < 1``.
    """
    req = int(min_ramp_beats)
    if req < 1:
        raise ValueError(f"min_ramp_beats must be >= 1, got {min_ramp_beats}")
    beats = np.asarray(bt, dtype=np.float64).reshape(-1)
    ibi = float(ibi_sec)
    anc = float(anchor_t)
    if (
        beats.size < 16
        or not np.isfinite(ibi)
        or ibi <= 1e-4
        or not np.isfinite(anc)
        or not bool(np.all(np.isfinite(beats)))
    ):
        return []

    k_all = np.rint((beats - anc) / ibi)
    s_res = beats - (anc + k_all * ibi)
    ibis = np.diff(beats)
    excess = ibis - ibi
    n_ibis = int(excess.size)
    max_step = MAX_RAMP_STEP_FRAC * ibi
    tol = float(drift_tol_sec)

    spans: list[tuple[int, int]] = []
    idx = 0
    while idx < n_ibis:
        best_j = -1
        best_cum = 0.0
        cum = 0.0
        pos = 0
        neg = 0
        win_hi = min(n_ibis, idx + MAX_RAMP_WINDOW_BEATS)
        for j in range(idx, win_hi):
            dk = float(excess[j])
            if abs(dk) > max_step:
                break
            cum += dk
            if dk > MIN_RAMP_STEP_SEC:
                pos += 1
            elif dk < -MIN_RAMP_STEP_SEC:
                neg += 1
            length = j - idx + 1
            if length >= req:
                frac = float(max(pos, neg)) / float(length)
                avg_rel = abs(cum) / (float(length) * ibi)
                if (
                    frac >= MIN_RAMP_SAME_SIGN_FRAC
                    and avg_rel >= MIN_RAMP_AVG_REL_IBI
                    and abs(cum) >= MIN_RAMP_CUM_DRIFT_SEC
                    and abs(cum) > abs(best_cum)
                ):
                    best_cum = cum
                    best_j = j + 1
        if best_j != -1:
            nb_lo = max(0, idx - 2)
            nb_hi = min(n_ibis, best_j + 4)
            pause_idxs = np.where(ibis[nb_lo:nb_hi] >= PAUSE_IBI_RATIO * ibi)[0]
            has_pause = bool(pause_idxs.size > 0)
            span_start = idx
            span_end = best_j
            if has_pause:
                span_start = min(idx, nb_lo + int(pause_idxs[0]))
                span_end = min(int(beats.size), nb_lo + int(pause_idxs[-1]) + 2)
                while (
                    span_end - 1 < n_ibis
                    and abs(float(excess[span_end - 1])) > MIN_RAMP_AVG_REL_IBI * ibi
                ):
                    span_end += 1
            pre = s_res[max(0, idx - 16) : idx]
            post = s_res[best_j : min(int(beats.size), best_j + 20)]
            has_phase_shift = False
            if pre.size >= 6 and post.size >= 10:
                pre_ok = float(np.mean(np.abs(pre) <= tol)) >= 0.70
                post_med = float(np.median(post))
                pre_med = float(np.median(pre))
                post_iqr = float(np.percentile(post, 75.0) - np.percentile(post, 25.0))
                if (
                    pre_ok
                    and abs(post_med - pre_med) >= POST_RAMP_PHASE_SHIFT_SEC
                    and post_iqr <= POST_RAMP_MAX_IQR_SEC
                    and abs(post_med) < OFFBEAT_RESID_MAX_FRAC * ibi
                ):
                    has_phase_shift = True
            if has_pause or has_phase_shift:
                end_i = min(int(beats.size), max(best_j, span_end))
                spans.append((span_start, end_i))
                idx = end_i
                continue
        idx += 1

    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1] + DRIFT_SPAN_MERGE_GAP_BEATS:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def split_sections_around_drift_spans(
    n_beats: int,
    drift_spans: list[tuple[int, int]],
) -> list[tuple[int, int, bool]]:
    """Partition ``[0, n_beats)`` into alternating steady and drift sections.

    Args:
        n_beats: Total number of beats in the beat grid.
        drift_spans: Sorted non-overlapping ``(start_idx, end_idx)`` drift spans.

    Returns:
        List of ``(start_idx, end_idx, is_drift)`` tuples covering ``[0, n_beats)``.
    """
    parts: list[tuple[int, int, bool]] = []
    cur = 0
    for s, e in drift_spans:
        s_clamped = max(cur, min(int(s), n_beats))
        e_clamped = max(s_clamped, min(int(e), n_beats))
        if s_clamped > cur:
            parts.append((cur, s_clamped, False))
        if e_clamped > s_clamped:
            parts.append((s_clamped, e_clamped, True))
        cur = e_clamped
    if cur < n_beats:
        parts.append((cur, n_beats, False))
    return parts


def regularize_around_drift_spans(
    beat_grid: beat_grid_mod.BeatGrid,
    drift_spans: list[tuple[int, int]],
    *,
    regularize_fn: collections.abc.Callable[..., beat_grid_mod.BeatGrid],
    audio_duration_sec: float | None = None,
    inlier_tol_sec: float = 0.035,
    min_inlier_fraction: float = 0.75,
    integer_bpm_tol: float = 0.03,
) -> beat_grid_mod.BeatGrid:
    """Regularize steady plateaus while preserving corroborated tempo-drift spans.

    Args:
        beat_grid: Input :class:`BeatGrid`.
        drift_spans: Corroborated ``(start_idx, end_idx)`` drift slices from
            :func:`find_corroborated_tempo_drift_spans`.
        regularize_fn: Callable implementing single-section tempo regularization.
        audio_duration_sec: Optional audio length for extending the final steady
            plateau through a quiet ending.
        inlier_tol_sec: Residual tolerance forwarded to plateau regularization.
        min_inlier_fraction: Minimum inlier fraction forwarded to plateau
            regularization.
        integer_bpm_tol: Integer-BPM lock tolerance forwarded to plateau
            regularization.

    Returns:
        Piecewise-regularized :class:`BeatGrid`, or ``beat_grid`` unchanged if
        no steady plateau improves cleanly.
    """
    bt = np.asarray(beat_grid.beat_times, dtype=np.float64).reshape(-1)
    db = np.asarray(beat_grid.downbeat_times, dtype=np.float64).reshape(-1)
    audio_dur: float | None = None
    if audio_duration_sec is not None:
        dur_f = float(audio_duration_sec)
        if np.isfinite(dur_f) and dur_f > 0.0:
            audio_dur = dur_f
    parts = split_sections_around_drift_spans(int(bt.size), drift_spans)
    merged_bt: list[np.ndarray] = []
    merged_db: list[np.ndarray] = []
    any_reg = False
    for s, e, is_drift in parts:
        sub_bt = bt[s:e]
        sub_db = (
            db[(db >= sub_bt[0] - 0.05) & (db <= sub_bt[-1] + 0.05)]
            if db.size > 0
            else np.zeros(0, dtype=np.float64)
        )
        if not is_drift and sub_bt.size >= 12:
            sub_bpm = beat_grid_mod.robust_bpm_from_beats(sub_bt)
            sub_grid = beat_grid_mod.BeatGrid(
                beat_times=sub_bt,
                downbeat_times=sub_db,
                bpm=sub_bpm,
                tracker=beat_grid.tracker,
            )
            sub_ibi = 60.0 / max(sub_bpm, 1.0)
            target_dur = float(sub_bt[-1]) + 0.75 * sub_ibi
            if e == bt.size and audio_dur is not None:
                target_dur = max(target_dur, audio_dur)
            sub_reg = regularize_fn(
                sub_grid,
                audio_duration_sec=target_dur,
                inlier_tol_sec=inlier_tol_sec,
                min_inlier_fraction=float(min_inlier_fraction),
                integer_bpm_tol=integer_bpm_tol,
                piecewise_sections=False,
                octave_aware=False,
            )
            if sub_reg is not sub_grid:
                lo_bound = float(sub_bt[0]) - 0.35 * sub_ibi
                if s > 0:
                    lo_bound = max(lo_bound, float(bt[s - 1]) + 0.50 * sub_ibi)
                hi_bound = (
                    target_dur
                    if (e == bt.size and audio_dur is not None)
                    else float(sub_bt[-1]) + 0.35 * sub_ibi
                )
                if e < bt.size:
                    hi_bound = min(hi_bound, float(bt[e]) - 0.50 * sub_ibi)
                sb = sub_reg.beat_times
                sb = sb[(sb >= lo_bound) & (sb <= hi_bound)]
                if sb.size >= 2:
                    any_reg = True
                    sd = sub_reg.downbeat_times
                    sd = (
                        sd[(sd >= sb[0] - 1e-4) & (sd <= sb[-1] + 1e-4)]
                        if sd.size > 0
                        else np.zeros(0, dtype=np.float64)
                    )
                else:
                    sb, sd = sub_bt, sub_db
            else:
                sb, sd = sub_bt, sub_db
        else:
            sb, sd = sub_bt, sub_db
        if merged_bt:
            min_t = float(merged_bt[-1][-1]) + 0.05
            sb = sb[sb >= min_t]
            sd = sd[sd >= min_t]
        if sb.size > 0:
            merged_bt.append(sb)
        if sd.size > 0:
            merged_db.append(sd)
    if not any_reg:
        return beat_grid
    cat_bt = beat_grid_mod.clean_beat_times(np.concatenate(merged_bt))
    if cat_bt.size < 2:
        return beat_grid
    cat_db = (
        beat_grid_mod.clean_beat_times(np.concatenate(merged_db))
        if merged_db
        else np.zeros(0, dtype=np.float64)
    )
    return beat_grid_mod.BeatGrid(
        beat_times=cat_bt,
        downbeat_times=cat_db,
        bpm=beat_grid_mod.robust_bpm_from_beats(cat_bt),
        tracker=beat_grid.tracker,
    )
