"""Acoustic-anchored tempo repair for chaotic unregularized leading song intros."""

from __future__ import annotations

import numpy as np

from stepcovnet.beat_tracking import beat_grid as beat_grid_mod

_BEATS_PER_BAR: int = 4
_MIN_REPAIR_GRID_BEATS: int = 24
_STEADY_WINDOW_BEATS: int = 16
_STEADY_BPM_SPAN: float = 1.0
_MIN_CHAOTIC_LEAD_BEATS: int = 4
_MIN_BODY_SHIFT_BEATS: int = 4
_CHAOTIC_SPIKE_BPM: float = beat_grid_mod.MAX_PLAUSIBLE_SEGMENT_BPM
_HARD_BURST_BPM: float = 300.0
_CHAOTIC_P90_P10_RATIO: float = 1.65
_CHAOTIC_ADJ_RATIO: float = 1.15
_CHAOTIC_ADJ_JUMP_FRAC: float = 0.25
_CHAOTIC_OSC_BPM: float = 1.0
_SEAM_INLIER_RUN_BEATS: int = 4
_MIN_RETAINED_STEADY_BEATS: int = 12
_MIN_BODY_BPM: float = 40.0
_MAX_BODY_BPM: float = beat_grid_mod.MAX_PLAUSIBLE_SEGMENT_BPM
_MIN_LEAD_DURATION_SEC: float = 2.0
_PLAUSIBLE_MIN_IBI_SEC: float = 0.25
_CAND_MIN_BPM: int = 40
_CAND_MAX_BPM: int = int(beat_grid_mod.MAX_PLAUSIBLE_SEGMENT_BPM)
_CAND_LOW_SCALE: float = 0.72
_CAND_HIGH_SCALE: float = 1.25
_GAUSSIAN_SIGMA_SEC: float = 0.010
_MIN_ENV_DT_SEC: float = 1e-4
_ENV_SCALE_MIN: float = 1e-6
_MIN_INTRO_TO_SONG_ENV_RATIO: float = 0.05
_MIN_IBI_EPS_SEC: float = 1e-6
_ZERO_ROUND_EPS_SEC: float = 1e-9
_ZERO_ROUND_SNAP_SEC: float = 2e-8
_DB_SEAM_EPS_SEC: float = 1e-4
_RAW_F1_TOL_SEC: float = 0.045
_RAW_F1_WEIGHT: float = 0.80
_SAME_TEMPO_TOL_BPM: float = 0.5
_SAME_TEMPO_BONUS: float = 0.20
_MIN_ACOUSTIC_CONTRAST: float = 0.03
_MIN_POSITIVE_BEAT_FRAC: float = 0.60
_MIN_ACCEPT_SCORE: float = 0.05
_SEAM_MARGIN_SEC: float = 0.05
_ENV_EDGE_MARGIN_SEC: float = 0.05
_LOOSE_INLIER_MIN_TOL_SEC: float = 0.075
_LOOSE_INLIER_TOL_MULT: float = 2.2
_LOOSE_INLIER_IBI_CAP: float = 0.28
_BODY_SHIFT_MAX_SEC: float = 0.040
_BODY_SHIFT_STEP_SEC: float = 0.002
_BODY_SHIFT_MAX_BEATS: int = 64
_OFFBEAT_QUARTER_FRAC: float = 0.25
_OFFBEAT_HALF_FRAC: float = 0.50
_MIN_ENV_SAMPLES: int = 3
_PERCENTILE_LOW: float = 10.0
_PERCENTILE_HIGH: float = 90.0
_BODY_BPM_DECIMALS: int = 2


def _nearest_abs_diffs(query: np.ndarray, ref_sorted: np.ndarray) -> np.ndarray:
    """Return nearest absolute timestamp distance from ``query`` to ``ref_sorted``.

    Args:
        query: 1-D query timestamps in seconds.
        ref_sorted: Non-empty 1-D sorted reference timestamps in seconds.
    """
    ins = np.searchsorted(ref_sorted, query)
    right = np.minimum(ins, ref_sorted.size - 1)
    left = np.maximum(ins - 1, 0)
    return np.minimum(
        np.abs(ref_sorted[right] - query),
        np.abs(ref_sorted[left] - query),
    )


def _estimate_body_attack_shift_sec(
    body_bt: np.ndarray,
    body_bpm: float,
    env_s: np.ndarray,
    env_times: np.ndarray,
    env_scale: float,
) -> float:
    """Return attack-onset phase shift aligning steady ``body_bt`` to ``env_s``.

    Restricts sampling to the contiguous steady-tempo plateau starting at
    ``body_bt[0]`` whose shifted timestamps lie strictly inside ``env_times``.

    Args:
        body_bt: Post-seam beat timestamps starting at the steady plateau.
        body_bpm: Median BPM of the steady plateau.
        env_s: Gaussian-smoothed onset envelope values.
        env_times: Strictly increasing timestamps corresponding to ``env_s``.
        env_scale: Non-negative envelope scale for zero-shift tie margin.
    """
    body_ibis = np.diff(body_bt)
    body_bpms = 60.0 / np.maximum(body_ibis, _MIN_IBI_EPS_SEC)
    plateau_len = 1
    max_len = min(int(body_bt.size), _BODY_SHIFT_MAX_BEATS)
    while (
        plateau_len < max_len
        and abs(float(body_bpms[plateau_len - 1]) - body_bpm) <= _STEADY_BPM_SPAN
    ):
        plateau_len += 1
    lo_t = float(env_times[0]) + _BODY_SHIFT_MAX_SEC
    hi_t = float(env_times[-1]) - _BODY_SHIFT_MAX_SEC
    plateau_bt = body_bt[:plateau_len]
    sample_bt = plateau_bt[(plateau_bt >= lo_t) & (plateau_bt <= hi_t)]
    if sample_bt.size < _MIN_BODY_SHIFT_BEATS:
        return 0.0
    shifts = np.arange(
        -_BODY_SHIFT_MAX_SEC,
        _BODY_SHIFT_MAX_SEC + 0.5 * _BODY_SHIFT_STEP_SEC,
        _BODY_SHIFT_STEP_SEC,
        dtype=np.float64,
    )
    scores = np.array(
        [float(np.mean(np.interp(sample_bt + s, env_times, env_s))) for s in shifts],
        dtype=np.float64,
    )
    best_idx = int(np.argmax(scores))
    zero_idx = int(np.argmin(np.abs(shifts)))
    if scores[best_idx] <= scores[zero_idx] + _ENV_SCALE_MIN * env_scale:
        return 0.0
    return float(shifts[best_idx])


def is_chaotic_beat_section(bt: np.ndarray) -> bool:
    """Return True when ``bt`` exhibits tracker bursts or oscillating IBI chaos.

    Flags:
    - Pure ``> 300 BPM`` bursts (``median_bpm > 300``).
    - Oscillating ``> 300 BPM`` sub-beat bursts with ``p90 / p10 > 1.15``.
    - Oscillating local chaos (``>= 25%`` adjacent intervals jumping by
      ``> 15%``) with either ``p90 / p10 > 1.65`` or (``max_bpm > 250`` and
      ``p90 / p10 > 1.15``).

    Clean multi-tempo medleys (including ``> 250 BPM`` A-B-A medleys), smooth
    or slightly jittered accelerandos/ritardandos crossing 250 BPM, and
    steady/slightly jittered 240–300 BPM passages return ``False``.

    Args:
        bt: 1-D beat timestamps in seconds.
    """
    arr = np.asarray(bt, dtype=np.float64).reshape(-1)
    if arr.size < _MIN_CHAOTIC_LEAD_BEATS or not np.all(np.isfinite(arr)):
        return False
    diffs = np.diff(arr)
    if not bool(np.all(diffs > 0.0)):
        return False
    bpms = 60.0 / np.maximum(diffs, _MIN_IBI_EPS_SEC)
    med_bpm = float(np.median(bpms))
    if med_bpm > _HARD_BURST_BPM:
        return True
    p10 = max(1.0, float(np.percentile(bpms, _PERCENTILE_LOW)))
    spread = float(np.percentile(bpms, _PERCENTILE_HIGH)) / p10
    dbpm = np.diff(bpms)
    oscillates = bool(np.any(dbpm > _CHAOTIC_OSC_BPM)) and bool(
        np.any(dbpm < -_CHAOTIC_OSC_BPM)
    )
    if not oscillates:
        return False
    adj_ratio = np.maximum(bpms[1:], bpms[:-1]) / np.minimum(bpms[1:], bpms[:-1])
    adj_jump_frac = float(np.mean(adj_ratio > _CHAOTIC_ADJ_RATIO))
    if adj_jump_frac >= _CHAOTIC_ADJ_JUMP_FRAC and (
        spread > _CHAOTIC_P90_P10_RATIO
        or (float(np.max(bpms)) > _CHAOTIC_SPIKE_BPM and spread > _CHAOTIC_ADJ_RATIO)
    ):
        return True
    return float(np.max(bpms)) > _HARD_BURST_BPM and spread > _CHAOTIC_ADJ_RATIO


def leading_non_inlier_count(
    reg_bt: np.ndarray,
    raw_bt: np.ndarray,
    *,
    tol_sec: float,
) -> int:
    """Return index of the first 4-beat inlier run of ``reg_bt`` against ``raw_bt``.

    Args:
        reg_bt: 1-D regularized lattice beat timestamps in seconds.
        raw_bt: 1-D raw section beat timestamps in seconds.
        tol_sec: Maximum absolute beat residual (seconds) for an inlier.
    """
    reg_arr = np.asarray(reg_bt, dtype=np.float64).reshape(-1)
    raw_arr = np.asarray(raw_bt, dtype=np.float64).reshape(-1)
    tol = float(tol_sec)
    if (
        reg_arr.size < _MIN_RETAINED_STEADY_BEATS + 1
        or raw_arr.size < _SEAM_INLIER_RUN_BEATS
        or not np.isfinite(tol)
        or tol < 0.0
        or not (np.all(np.isfinite(reg_arr)) and np.all(np.isfinite(raw_arr)))
    ):
        return 0
    raw_sorted = np.sort(raw_arr)
    max_start = int(reg_arr.size) - _MIN_RETAINED_STEADY_BEATS
    for idx in range(0, max_start + 1):
        win = reg_arr[idx : idx + _SEAM_INLIER_RUN_BEATS]
        if bool(np.all(_nearest_abs_diffs(win, raw_sorted) <= tol)):
            return idx
    return 0


def trim_chaotic_section_lead(
    prev_bt: np.ndarray,
    sec_bt: np.ndarray,
    reg_bt: np.ndarray,
    reg_db: np.ndarray,
    *,
    tol_sec: float,
    min_inlier_fraction: float = 0.85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return leading non-inlier beats from a regularized body back to a chaotic intro.

    Args:
        prev_bt: Beat timestamps of the preceding unregularized chaotic intro.
        sec_bt: Unregularized raw beats of the current section.
        reg_bt: Regularized lattice beats of the current section.
        reg_db: Regularized downbeat timestamps of the current section.
        tol_sec: Maximum beat residual (seconds) for an inlier.
        min_inlier_fraction: Strict inlier fraction below which loose trimmed-fit
            tolerance is applied to avoid over-trimming jittered steady bodies.

    Returns:
        Tuple ``(updated_prev_bt, trimmed_reg_bt, trimmed_reg_db)``.
    """
    prev_arr = np.asarray(prev_bt, dtype=np.float64).reshape(-1)
    sec_arr = np.asarray(sec_bt, dtype=np.float64).reshape(-1)
    reg_arr = np.asarray(reg_bt, dtype=np.float64).reshape(-1)
    reg_db_arr = np.asarray(reg_db, dtype=np.float64).reshape(-1)
    eff_tol = float(tol_sec)
    min_inlier = float(min_inlier_fraction)
    if (
        prev_arr.size == 0
        or reg_arr.size < _MIN_RETAINED_STEADY_BEATS + 1
        or sec_arr.size == 0
        or not np.isfinite(eff_tol)
        or eff_tol < 0.0
        or not np.isfinite(min_inlier)
        or not (0.0 <= min_inlier <= 1.0)
        or not (
            np.all(np.isfinite(prev_arr))
            and (prev_arr.size < 2 or bool(np.all(np.diff(prev_arr) > 0.0)))
            and np.all(np.isfinite(sec_arr))
            and np.all(np.isfinite(reg_arr))
            and bool(np.all(np.diff(reg_arr) > 0.0))
            and np.all(np.isfinite(reg_db_arr))
        )
    ):
        return prev_bt, reg_bt, reg_db
    sec_sorted = np.sort(sec_arr)
    sec_dists = _nearest_abs_diffs(reg_arr, sec_sorted)
    if float(np.mean(sec_dists <= eff_tol)) < min_inlier:
        sec_ibi = float(np.median(np.diff(reg_arr)))
        loose_tol = min(
            max(_LOOSE_INLIER_MIN_TOL_SEC, _LOOSE_INLIER_TOL_MULT * eff_tol),
            _LOOSE_INLIER_IBI_CAP * sec_ibi,
        )
        eff_tol = max(eff_tol, loose_tol)
    lead_trim = leading_non_inlier_count(reg_arr, sec_sorted, tol_sec=eff_tol)
    if lead_trim <= 0:
        return prev_bt, reg_bt, reg_db
    seam_t = float(reg_arr[lead_trim])
    lead_raw = sec_sorted[sec_sorted < seam_t - _SEAM_MARGIN_SEC]
    if lead_raw.size > 0:
        raw_on_lead_reg = _nearest_abs_diffs(lead_raw, reg_arr[:lead_trim])
        if float(np.mean(raw_on_lead_reg <= eff_tol)) >= min_inlier:
            return prev_bt, reg_bt, reg_db
    prev_end = float(prev_arr[-1])
    extra_new = lead_raw[lead_raw > prev_end + _SEAM_MARGIN_SEC]
    updated_prev = (
        np.concatenate([prev_arr, extra_new]) if extra_new.size > 0 else prev_bt
    )
    trimmed_bt = reg_arr[lead_trim:]
    trimmed_db = (
        reg_db_arr[reg_db_arr >= float(trimmed_bt[0]) - _DB_SEAM_EPS_SEC]
        if reg_db_arr.size > 0
        else np.zeros(0, dtype=np.float64)
    )
    return updated_prev, trimmed_bt, trimmed_db


def _clean_plausible_lead_beats(lead_bt: np.ndarray) -> np.ndarray:
    """Return non-burst lead beats separated by at least ``_PLAUSIBLE_MIN_IBI_SEC``.

    Args:
        lead_bt: Non-empty 1-D sorted leading beat timestamps in seconds.
    """
    kept = [float(lead_bt[0])]
    for t in lead_bt[1:]:
        tf = float(t)
        if tf - kept[-1] >= _PLAUSIBLE_MIN_IBI_SEC:
            kept.append(tf)
    return np.asarray(kept, dtype=np.float64)


def _symmetric_beat_f1(
    pred: np.ndarray,
    ref: np.ndarray,
    *,
    tol_sec: float,
) -> float:
    """Return one-to-one beat F1 between ``pred`` and ``ref`` within ``tol_sec``.

    Args:
        pred: Non-empty 1-D candidate beat timestamps in seconds.
        ref: Non-empty 1-D reference beat timestamps in seconds.
        tol_sec: Maximum absolute timestamp difference for a match.
    """
    used = np.zeros(ref.size, dtype=bool)
    hits = 0
    for p in pred:
        idx = int(np.argmin(np.abs(ref - p)))
        if not used[idx] and abs(float(ref[idx]) - float(p)) <= tol_sec:
            used[idx] = True
            hits += 1
    if hits == 0:
        return 0.0
    return (2.0 * float(hits)) / float(pred.size + ref.size)


def _smooth_onset_envelope(
    onset_env: np.ndarray,
    env_times: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Return Gaussian-smoothed onset envelope and song peak amplitude.

    Uses ``sigma = max(1, round(10 ms / median(dt)))`` frames (at least one
    frame when ``dt > 10 ms``).

    Args:
        onset_env: Non-negative 1-D onset envelope array (length ``>= 3``).
        env_times: Strictly increasing 1-D timestamp array for ``onset_env``.
    """
    dt = float(np.median(np.diff(env_times)))
    sig_frames = max(1, int(round(_GAUSSIAN_SIGMA_SEC / max(dt, _MIN_ENV_DT_SEC))))
    half_w = min(3 * sig_frames, (int(onset_env.size) - 1) // 2)
    xs = np.arange(-half_w, half_w + 1, dtype=np.float64)
    kern = np.exp(-0.5 * (xs / float(sig_frames)) ** 2)
    kern /= float(np.sum(kern))
    env_s = np.convolve(onset_env, kern, mode="same")
    return env_s, float(np.max(env_s))


def _rebuild_repaired_downbeats(
    best_beats: np.ndarray,
    body_bt: np.ndarray,
    orig_db: np.ndarray,
    *,
    t_seam: float,
) -> np.ndarray:
    """Return consensus body downbeats with bar phase projected across ``best_beats``.

    Assumes ``body_bt`` begins at the regularized steady plateau seam
    ``t_seam``, so genuine body downbeats lie on or after
    ``t_seam - _DB_SEAM_EPS_SEC``.

    Args:
        best_beats: Repaired leading intro beat timestamps strictly before ``t_seam``.
        body_bt: Steady post-seam beat timestamps starting at ``t_seam``.
        orig_db: Raw input downbeat timestamps.
        t_seam: Seam timestamp separating intro and steady body.
    """
    orig_arr = np.asarray(orig_db, dtype=np.float64).reshape(-1)
    cand_body_db = orig_arr[
        np.isfinite(orig_arr) & (orig_arr >= t_seam - _DB_SEAM_EPS_SEC)
    ]
    if cand_body_db.size == 0:
        return np.zeros(0, dtype=np.float64)
    matched_db, matched_idx = beat_grid_mod.match_downbeats_to_beats(
        body_bt, cand_body_db
    )
    body_phase = beat_grid_mod.dominant_phase_from_matched_indices(
        int(body_bt.size), matched_idx
    )
    if body_phase is None:
        return np.zeros(0, dtype=np.float64)
    body_db = matched_db[np.mod(matched_idx, _BEATS_PER_BAR) == body_phase]
    n_intro_beats = int(best_beats.size)
    first_body_db_idx = n_intro_beats + body_phase
    intro_idxs = list(
        range(first_body_db_idx % _BEATS_PER_BAR, n_intro_beats, _BEATS_PER_BAR)
    )
    intro_db = best_beats[intro_idxs]
    return beat_grid_mod.clean_beat_times(np.concatenate([intro_db, body_db]))


def repair_chaotic_leading_intro(
    beat_grid: beat_grid_mod.BeatGrid,
    onset_env: np.ndarray,
    env_times: np.ndarray,
) -> beat_grid_mod.BeatGrid:
    """Replace an unregularized chaotic intro with an acoustic-anchored lattice.

    Activates only when ``beat_grid`` starts with ``>= 4`` chaotic beats
    (flagged by :func:`is_chaotic_beat_section`) spanning at least ``2.0 s``
    immediately before a steady plateau of ``16`` intervals (``17`` beats)
    whose median tempo lies in ``[40, 250] BPM``. Scores integer candidate
    tempos inside the octave-free band ``[0.72 * body_bpm, 1.25 * body_bpm]``
    (clamped to ``[40, 250] BPM``, plus ``round(body_bpm, 2)``) anchored
    backward from the plateau seam using bounded ``[-1, 1]`` on-beat vs
    averaged symmetric quarter/half-beat offbeat contrast (normalized by
    intro peak amplitude), symmetric F1 against non-burst raw beats, and a
    ``+0.20`` same-tempo tie-break bonus.

    Args:
        beat_grid: Input regularized :class:`BeatGrid`.
        onset_env: 1-D non-negative short-window attack-onset envelope array.
        env_times: Strictly increasing 1-D timestamp array for ``onset_env``.

    Returns:
        Repaired :class:`BeatGrid`, or ``beat_grid`` unchanged when no chaotic
        leading intro is present or no candidate tempo clears the score gates.
    """
    bt = np.asarray(beat_grid.beat_times, dtype=np.float64).reshape(-1)
    env = np.asarray(onset_env, dtype=np.float64).reshape(-1)
    et = np.asarray(env_times, dtype=np.float64).reshape(-1)
    if (
        bt.size < _MIN_REPAIR_GRID_BEATS
        or env.size < _MIN_ENV_SAMPLES
        or et.size != env.size
        or not (
            np.all(np.isfinite(bt))
            and np.all(np.isfinite(env))
            and np.all(env >= 0.0)
            and np.all(np.isfinite(et))
            and bool(np.all(np.diff(et) > 0.0))
        )
    ):
        return beat_grid

    ibis = np.diff(bt)
    bpms = 60.0 / np.maximum(ibis, _MIN_IBI_EPS_SEC)
    first_steady: int | None = None
    for idx in range(0, int(bpms.size) - _STEADY_WINDOW_BEATS + 1):
        win = bpms[idx : idx + _STEADY_WINDOW_BEATS]
        if float(np.max(win) - np.min(win)) <= _STEADY_BPM_SPAN:
            first_steady = idx
            break
    if first_steady is None or first_steady < _MIN_CHAOTIC_LEAD_BEATS:
        return beat_grid

    body_bpm = float(
        np.median(bpms[first_steady : first_steady + _STEADY_WINDOW_BEATS])
    )
    if not (_MIN_BODY_BPM <= body_bpm <= _MAX_BODY_BPM):
        return beat_grid

    if not is_chaotic_beat_section(bt[:first_steady]):
        return beat_grid

    t_seam = float(bt[first_steady])
    t_start = max(0.0, float(bt[0]))
    if (
        t_seam - t_start < _MIN_LEAD_DURATION_SEC
        or float(et[0]) > t_start + _ENV_EDGE_MARGIN_SEC
        or float(et[-1]) < t_seam - _ENV_EDGE_MARGIN_SEC
    ):
        return beat_grid

    lead_raw_p = _clean_plausible_lead_beats(bt[:first_steady])
    lo_bpm = max(_CAND_MIN_BPM, int(np.floor(body_bpm * _CAND_LOW_SCALE)))
    hi_bpm = min(_CAND_MAX_BPM, int(np.ceil(body_bpm * _CAND_HIGH_SCALE)))
    cands = sorted(
        {float(b) for b in range(lo_bpm, hi_bpm + 1)}
        | {round(body_bpm, _BODY_BPM_DECIMALS)}
    )

    env_s, song_max = _smooth_onset_envelope(env, et)
    intro_env = env_s[(et >= t_start) & (et <= t_seam)]
    if intro_env.size == 0:
        return beat_grid
    env_scale = float(np.max(intro_env))
    if env_scale <= max(_ENV_SCALE_MIN, _MIN_INTRO_TO_SONG_ENV_RATIO * song_max):
        return beat_grid

    body_bt = bt[first_steady:]
    body_shift = _estimate_body_attack_shift_sec(
        body_bt, body_bpm, env_s, et, env_scale
    )

    best_score = -float("inf")
    best_beats: np.ndarray | None = None
    for cand_bpm in cands:
        ibi = 60.0 / cand_bpm
        n_back = int(np.floor((t_seam - t_start + _ZERO_ROUND_EPS_SEC) / ibi))
        if n_back < _MIN_CHAOTIC_LEAD_BEATS:
            continue
        ks = np.arange(n_back, 0, -1, dtype=np.float64)
        cand_ts = t_seam - ks * ibi
        cand_ts = np.where(
            (cand_ts < 0.0) & (cand_ts >= -_ZERO_ROUND_SNAP_SEC), 0.0, cand_ts
        )
        scored_ts = cand_ts[1:] + body_shift
        on_vals = np.interp(scored_ts, et, env_s)
        off_q = 0.5 * (
            np.interp(scored_ts - _OFFBEAT_QUARTER_FRAC * ibi, et, env_s)
            + np.interp(scored_ts + _OFFBEAT_QUARTER_FRAC * ibi, et, env_s)
        )
        off_h = 0.5 * (
            np.interp(scored_ts - _OFFBEAT_HALF_FRAC * ibi, et, env_s)
            + np.interp(scored_ts + _OFFBEAT_HALF_FRAC * ibi, et, env_s)
        )
        diffs = on_vals - 0.5 * (off_q + off_h)
        contrast = float(np.mean(diffs)) / env_scale
        if (
            contrast < _MIN_ACOUSTIC_CONTRAST
            or float(np.mean(diffs > 0.0)) < _MIN_POSITIVE_BEAT_FRAC
        ):
            continue
        raw_f1 = (
            _symmetric_beat_f1(cand_ts, lead_raw_p, tol_sec=_RAW_F1_TOL_SEC)
            if lead_raw_p.size >= _MIN_CHAOTIC_LEAD_BEATS
            else 0.0
        )
        same_bonus = (
            _SAME_TEMPO_BONUS
            if abs(cand_bpm - body_bpm) <= _SAME_TEMPO_TOL_BPM
            else 0.0
        )
        score = contrast + _RAW_F1_WEIGHT * raw_f1 + same_bonus
        if score > best_score:
            best_score = score
            best_beats = cand_ts

    if best_beats is None or best_score <= _MIN_ACCEPT_SCORE:
        return beat_grid

    new_bt = np.concatenate([best_beats, body_bt])
    new_db = _rebuild_repaired_downbeats(
        best_beats,
        body_bt,
        np.asarray(beat_grid.downbeat_times, dtype=np.float64),
        t_seam=t_seam,
    )
    return beat_grid_mod.BeatGrid(
        beat_times=new_bt,
        downbeat_times=new_db,
        bpm=beat_grid_mod.robust_bpm_from_beats(new_bt),
        tracker=beat_grid.tracker,
    )


__all__ = [
    "is_chaotic_beat_section",
    "leading_non_inlier_count",
    "repair_chaotic_leading_intro",
    "trim_chaotic_section_lead",
]
