"""Acoustic half-time detection and beat-grid doubling helpers."""

from __future__ import annotations

import numpy as np

from stepcovnet.beat_tracking import (
    beat_grid as beat_grid_mod,
)
from stepcovnet.beat_tracking import (
    lattice_core,
    onset_envelope,
)

SIXTEENTH_GUARD_MIN_BPM: float = 85.0
SIXTEENTH_GUARD_MAX_BPM: float = 110.0
SIXTEENTH_MIN_QUARTER_RATIO: float = 0.65
SIXTEENTH_MIN_TO_HALF_RATIO: float = 0.75
SIXTEENTH_DOMINANT_QUARTER_RATIO: float = 0.40
HIGHBAND_STANDARD_MAX_BPM: float = 100.0
HIGHBAND_FAST_MIN_FULL_RATIO: float = 0.88
HIGHBAND_FAST_MIN_H_RATIO: float = 0.88
DOUBLETIME_MIN_BPM: float = 180.0
DOUBLETIME_MAX_BPM: float = 250.0
DOUBLETIME_MIN_HALF_COMB_GAIN: float = 1.25
DOUBLETIME_MIN_HALF_COMB_RATIO: float = 2.0
DOUBLETIME_MAX_PARITY_RATIO: float = 0.45
DOUBLETIME_MAX_FULL_COMB_HALF_RATIO: float = 0.55
DOUBLETIME_MAX_LOWBAND_PARITY_RATIO: float = 0.55
DOUBLETIME_MIN_QUARTER_MATCH_FRAC: float = 0.75
DOUBLETIME_MAX_QUARTER_PARITY_RATIO: float = 0.60


def _has_strong_sixteenth_pulse(
    acc_s: np.ndarray,
    b0: int,
    n_bins: int,
    *,
    min_quarter_ratio: float = SIXTEENTH_MIN_QUARTER_RATIO,
    min_to_half_ratio: float = SIXTEENTH_MIN_TO_HALF_RATIO,
    dominant_quarter_ratio: float = SIXTEENTH_DOMINANT_QUARTER_RATIO,
) -> bool:
    """Return True when both 16th-note quarter-beat bins rival main and half-beat energy.

    Args:
        acc_s: Smoothed 1-beat onset comb profile array.
        b0: Argmax main-beat bin index in ``acc_s``.
        n_bins: Number of phase bins in ``acc_s`` (must be ``>= 12``).
        min_quarter_ratio: Minimum ``q_min / main_peak`` ratio for uniform
            16th-note grooves.
        min_to_half_ratio: Minimum ``q_min / half_rel`` ratio for uniform
            16th-note grooves.
        dominant_quarter_ratio: Minimum ``q_min / main_peak`` ratio when both
            16th-note bins exceed the half-beat peak (``q_min >= half_rel``).
    """
    if n_bins < 12 or acc_s.size < n_bins or not bool(np.all(np.isfinite(acc_s))):
        return False
    acc_rel = np.maximum(acc_s - float(np.median(acc_s)), 0.0)
    b_q1 = (b0 + n_bins // 4) % n_bins
    b_q3 = (b0 + (3 * n_bins) // 4) % n_bins
    b_half = (b0 + n_bins // 2) % n_bins
    q1_win = max(float(acc_rel[(b_q1 + d) % n_bins]) for d in (-2, -1, 0, 1, 2))
    q3_win = max(float(acc_rel[(b_q3 + d) % n_bins]) for d in (-2, -1, 0, 1, 2))
    half_rel = max(float(acc_rel[(b_half + d) % n_bins]) for d in (-2, -1, 0, 1, 2))
    q_min = min(q1_win, q3_win)
    main_peak = max(float(acc_rel[b0]), 1e-6)
    q_ratio = q_min / main_peak
    return (
        q_ratio >= float(min_quarter_ratio)
        and q_min >= float(min_to_half_ratio) * half_rel
    ) or (q_ratio >= float(dominant_quarter_ratio) and q_min >= half_rel)


def two_beat_highband_symmetry(
    env_hi: np.ndarray,
    t_hi_sec: np.ndarray,
    dt_hi: float,
    cur_bpm: float,
    b0: int,
    n_bins: int,
) -> float:
    """Measure 2-beat period-1 symmetry of ``> 2 kHz`` energy for 95–110 BPM tracks.

    In a genuine ``95–110 BPM`` 4/4 groove, alternating kick (beats 1/3) and
    snare (beats 2/4) or uneven 8th-note hi-hat accents break 2-beat symmetry,
    whereas a ``190–220 BPM`` halftime track tracked at ``0.5×`` places kicks on
    both main beats and snares on both half-beats.

    Args:
        env_hi: High-band (``> 2 kHz``) onset envelope slice.
        t_hi_sec: Timestamp grid corresponding to ``env_hi``.
        dt_hi: Frame spacing of ``t_hi_sec`` in seconds.
        cur_bpm: Candidate steady-section tempo in BPM.
        b0: Argmax bin index in the 1-beat full-band comb profile.
        n_bins: Bin count of the 1-beat full-band comb profile.

    Returns:
        Minimum of main-beat and half-beat 2-beat symmetry ratios in ``[0, 1]``.
    """
    acc2, _ = lattice_core.onset_comb_profile(env_hi, t_hi_sec, dt_hi, 0.5 * cur_bpm)
    n2 = acc2.size
    k0 = int(round((b0 + 0.5) / max(n_bins, 1) * (0.5 * n2))) % n2

    def _peak(center: int) -> float:
        return max(float(acc2[(center + d) % n2]) for d in (-2, -1, 0, 1, 2))

    v0 = _peak(k0)
    v1 = _peak(k0 + n2 // 2)
    h0 = _peak(k0 + n2 // 4)
    h1 = _peak(k0 + (3 * n2) // 4)
    sym_main = min(v0, v1) / max(v0, v1, 1e-9)
    sym_half = min(h0, h1) / max(h0, h1, 1e-9)
    return min(sym_main, sym_half)


def should_double_halftime_window(
    cur_bpm: float,
    onset_env: np.ndarray,
    env_times: np.ndarray,
    highband_cache: list[tuple[np.ndarray, np.ndarray]],
    y: np.ndarray | None,
    sr: int | None,
    *,
    t_lo: float | None = None,
    t_hi: float | None = None,
) -> bool:
    """Return True when half-beat acoustic energy justifies doubling ``cur_bpm``.

    Args:
        cur_bpm: Candidate steady-section tempo in BPM.
        onset_env: 1-D attack-onset envelope array.
        env_times: 1-D timestamp grid corresponding to ``onset_env``.
        highband_cache: Single-element cache storing lazy ``(env_hi, t_hi)``.
        y: Optional mono audio waveform for ``> 2 kHz`` backbeat verification.
        sr: Optional audio sample rate paired with ``y``.
        t_lo: Optional window start timestamp in seconds for section slicing.
        t_hi: Optional window end timestamp in seconds for section slicing.

    Returns:
        ``True`` if full-band or high-band half-beat comb energy meets thresholds.
    """
    if t_lo is not None and t_hi is not None:
        mask = (env_times >= t_lo) & (env_times <= t_hi)
        sec_env = onset_env[mask]
        sec_times = env_times[mask]
    else:
        sec_env = onset_env
        sec_times = env_times
    if sec_times.size < 64:
        return False
    dt = float(sec_times[1] - sec_times[0])
    if dt <= 0.0:
        return False

    acc_s, _ = lattice_core.onset_comb_profile(sec_env, sec_times, dt, cur_bpm)
    n_bins = acc_s.size
    b0 = int(np.argmax(acc_s))
    b_half = (b0 + n_bins // 2) % n_bins
    half_win = max(float(acc_s[(b_half + d) % n_bins]) for d in (-2, -1, 0, 1, 2))
    if (
        SIXTEENTH_GUARD_MIN_BPM <= cur_bpm <= SIXTEENTH_GUARD_MAX_BPM
        and _has_strong_sixteenth_pulse(acc_s, b0, n_bins)
    ):
        return False
    full_ratio = half_win / max(float(acc_s[b0]), 1e-6)
    if full_ratio >= 0.90:
        return True
    if (
        cur_bpm <= 110.0
        and 2.0 * cur_bpm <= 220.0
        and full_ratio >= 0.35
        and y is not None
        and sr is not None
    ):
        if not highband_cache:
            highband_cache.append(
                onset_envelope.compute_highband_onset_envelope(y, int(sr))
            )
        env_hi_full, t_hi_full = highband_cache[0]
        if t_lo is not None and t_hi is not None:
            hi_mask = (t_hi_full >= t_lo) & (t_hi_full <= t_hi)
            env_hi = env_hi_full[hi_mask]
            t_hi_sec = t_hi_full[hi_mask]
        else:
            env_hi = env_hi_full
            t_hi_sec = t_hi_full
        if t_hi_sec.size >= 64:
            dt_hi = float(t_hi_sec[1] - t_hi_sec[0])
            if dt_hi > 0.0:
                acc_hi, _ = lattice_core.onset_comb_profile(
                    env_hi, t_hi_sec, dt_hi, cur_bpm
                )
                nb_hi = acc_hi.size
                bh_hi = (int(round(b0 * nb_hi / n_bins)) + nb_hi // 2) % nb_hi
                h_bh = max(
                    float(acc_hi[(bh_hi + d) % nb_hi]) for d in (-2, -1, 0, 1, 2)
                )
                h_max = float(np.max(acc_hi))
                h_med = float(np.median(acc_hi))
                # Eliminate the 95 BPM 0.97 step cliff: allow h_bh/h_max >= 0.78
                # up to 100 BPM when >2 kHz off-beat prominence (>= 1.8x median)
                # is backed by 2-beat bar symmetry (>= 0.80), blocking genuine
                # 95-100 BPM 4/4 kick/snare + 8th-hat tracks. Above 100 BPM
                # (2x > 200 BPM), require near-equal full-band and high-band
                # half-beat energy (>= 0.88) so normal 101-110 BPM pop/house
                # grooves with crisp 8th hi-hats are not doubled to 202-220 BPM.
                min_med_mult = 1.5 if cur_bpm <= 95.0 else 1.8
                h_ratio = (h_bh / h_max) if h_max > 1e-6 else 0.0
                if cur_bpm > HIGHBAND_STANDARD_MAX_BPM:
                    if (
                        h_max > 1e-6
                        and full_ratio >= HIGHBAND_FAST_MIN_FULL_RATIO
                        and h_ratio >= HIGHBAND_FAST_MIN_H_RATIO
                        and h_bh > min_med_mult * h_med
                        and two_beat_highband_symmetry(
                            env_hi, t_hi_sec, dt_hi, cur_bpm, b0, n_bins
                        )
                        >= 0.80
                    ):
                        return True
                elif h_max > 1e-6 and h_ratio >= 0.78 and h_bh > min_med_mult * h_med:
                    if cur_bpm <= 95.0:
                        return True
                    if (
                        two_beat_highband_symmetry(
                            env_hi, t_hi_sec, dt_hi, cur_bpm, b0, n_bins
                        )
                        >= 0.80
                    ):
                        return True
                elif (
                    h_max > 1e-6
                    and full_ratio >= 0.65
                    and h_ratio >= 0.64
                    and h_bh > 2.0 * h_med
                    and two_beat_highband_symmetry(
                        env_hi, t_hi_sec, dt_hi, cur_bpm, b0, n_bins
                    )
                    >= 0.90
                ):
                    return True
    return False


def should_double_halftime_track(
    cur_bpm: float,
    onset_env: np.ndarray,
    env_times: np.ndarray,
    highband_cache: list[tuple[np.ndarray, np.ndarray]],
    y: np.ndarray | None,
    sr: int | None,
    *,
    t_lo: float | None = None,
    t_hi: float | None = None,
) -> bool:
    """Evaluate half-time doubling globally and across active rhythmic windows.

    Args:
        cur_bpm: Candidate steady-section tempo in BPM.
        onset_env: 1-D attack-onset envelope array.
        env_times: 1-D timestamp grid corresponding to ``onset_env``.
        highband_cache: Single-element cache storing lazy ``(env_hi, t_hi)``.
        y: Optional mono audio waveform for ``> 2 kHz`` backbeat verification.
        sr: Optional audio sample rate paired with ``y``.
        t_lo: Optional window start timestamp in seconds for section slicing.
        t_hi: Optional window end timestamp in seconds for section slicing.

    Returns:
        ``True`` if global or active-window checks justify doubling ``cur_bpm``.
    """
    if should_double_halftime_window(
        cur_bpm,
        onset_env,
        env_times,
        highband_cache,
        y,
        sr,
        t_lo=t_lo,
        t_hi=t_hi,
    ):
        return True

    span_lo = float(env_times[0]) if t_lo is None else float(t_lo)
    span_hi = float(env_times[-1]) if t_hi is None else float(t_hi)
    if span_hi - span_lo < 30.0:
        return False

    span_mask = (env_times >= span_lo) & (env_times <= span_hi)
    if not np.any(span_mask):
        return False
    mean_env = float(np.mean(onset_env[span_mask]))
    if mean_env <= 1e-12:
        return False

    n_active = 0
    n_passed = 0
    w_start = span_lo
    while w_start + 15.0 <= span_hi + 1e-6:
        w_end = min(span_hi, w_start + 20.0)
        w_mask = (env_times >= w_start) & (env_times <= w_end)
        if (
            np.sum(w_mask) >= 64
            and float(np.mean(onset_env[w_mask])) >= 0.40 * mean_env
        ):
            n_active += 1
            if should_double_halftime_window(
                cur_bpm,
                onset_env,
                env_times,
                highband_cache,
                y,
                sr,
                t_lo=w_start,
                t_hi=w_end,
            ):
                n_passed += 1
        w_start += 10.0

    return n_active >= 2 and (float(n_passed) / float(n_active)) >= 0.60


def align_section_downbeats(
    doubled_bt: np.ndarray,
    sec_db: np.ndarray,
    *,
    inlier_tol_sec: float = 0.035,
) -> np.ndarray:
    """Align section downbeats to the dominant mod-4 bar phase on ``doubled_bt``.

    Args:
        doubled_bt: Strictly increasing doubled beat timestamps for one section.
        sec_db: Existing downbeat timestamps belonging to the section.
        inlier_tol_sec: Maximum residual in seconds to match ``sec_db`` onto
            ``doubled_bt``.

    Returns:
        1-D array of bar-aligned downbeat timestamps from ``doubled_bt``.
    """
    idx_hi = np.searchsorted(doubled_bt, sec_db, side="left")
    idx_lo = np.clip(idx_hi - 1, 0, doubled_bt.size - 1)
    idx_hi = np.clip(idx_hi, 0, doubled_bt.size - 1)
    err_lo = np.abs(sec_db - doubled_bt[idx_lo])
    err_hi = np.abs(sec_db - doubled_bt[idx_hi])
    nearest = np.where(err_hi < err_lo, idx_hi, idx_lo)
    min_err = np.minimum(err_lo, err_hi)
    valid = nearest[min_err <= float(inlier_tol_sec)]
    if valid.size == 0:
        return doubled_bt[::4]
    counts = np.bincount(np.mod(valid, 4), minlength=4)
    bar_phase = int(np.argmax(counts))
    return doubled_bt[bar_phase::4]


def maybe_double_halftime_from_onset_envelope(
    beat_grid: beat_grid_mod.BeatGrid,
    onset_env: np.ndarray,
    env_times: np.ndarray,
    *,
    y: np.ndarray | None = None,
    sr: int | None = None,
) -> beat_grid_mod.BeatGrid:
    """Double steady half-time grids or sections with strong half-beat energy.

    Constant-tempo tracks run globally; variable-tempo tracks segment into
    steady tempo sections and insert half-beat midpoints inside any steady
    ``60–110 BPM`` section whose onset envelope meets the doubling criterion.

    Args:
        beat_grid: Input :class:`BeatGrid`.
        onset_env: 1-D attack-onset envelope array.
        env_times: 1-D timestamp grid corresponding to ``onset_env``.
        y: Optional mono audio waveform used for high-band (``> 2 kHz``) snare/hat
            backbeat verification on slow ``60–110 BPM`` half-time tracks.
        sr: Optional audio sample rate paired with ``y``.

    Returns:
        Doubled :class:`BeatGrid` if steady half-time acoustic double-pulse is
        detected globally or within any steady section, otherwise ``beat_grid``
        unchanged.
    """
    bt = np.asarray(beat_grid.beat_times, dtype=np.float64).reshape(-1)
    if bt.size < 16 or env_times.size < 64:
        return beat_grid
    ibis = np.diff(bt)

    highband_cache: list[tuple[np.ndarray, np.ndarray]] = []
    if float(np.max(ibis) - np.min(ibis)) <= 0.005:
        dur = float(env_times[-1])
        cur_bpm = float(beat_grid.bpm)
        if dur < 20.0 or not (60.0 <= cur_bpm <= 110.0):
            return beat_grid
        if not should_double_halftime_track(
            cur_bpm, onset_env, env_times, highband_cache, y, sr
        ):
            return beat_grid
        ibi_2x = 60.0 / (2.0 * cur_bpm)
        return lattice_core.build_regularized_beat_grid(
            beat_grid,
            ibi_2x,
            float(bt[0]),
            audio_duration_sec=dur,
        )

    sections = lattice_core.segment_beats_by_tempo(
        bt, rel_tol=0.06, min_section_beats=12, octave_folded=False
    )
    if len(sections) <= 1:
        med_ibi = float(np.median(ibis))
        cur_bpm = 60.0 / max(med_ibi, 1e-6)
        dur = float(env_times[-1])
        if (
            dur >= 20.0
            and 60.0 <= cur_bpm <= 110.0
            and float(np.mean(np.abs(ibis - med_ibi) <= 0.005)) >= 0.85
            and should_double_halftime_track(
                cur_bpm, onset_env, env_times, highband_cache, y, sr
            )
        ):
            return lattice_core.build_regularized_beat_grid(
                beat_grid,
                0.5 * med_ibi,
                float(bt[0]),
                audio_duration_sec=dur,
            )
        return beat_grid

    db = np.asarray(beat_grid.downbeat_times, dtype=np.float64).reshape(-1)
    new_bt_parts: list[np.ndarray] = []
    new_db_parts: list[np.ndarray] = []
    any_doubled = False
    for idx, (s, e_idx) in enumerate(sections):
        sec_bt = bt[s:e_idx]
        if db.size > 0:
            db_lo = (
                float("-inf") if idx == 0 else 0.5 * (float(bt[s - 1]) + float(bt[s]))
            )
            db_hi = (
                float("inf")
                if e_idx >= bt.size
                else 0.5 * (float(bt[e_idx - 1]) + float(bt[e_idx]))
            )
            sec_db = db[(db >= db_lo) & (db < db_hi)]
        else:
            sec_db = np.zeros(0, dtype=np.float64)

        sec_ibis = np.diff(sec_bt)
        sec_dur = float(sec_bt[-1] - sec_bt[0]) if sec_bt.size >= 2 else 0.0
        sec_bpm = (
            beat_grid_mod.robust_bpm_from_beats(sec_bt) if sec_bt.size >= 2 else 0.0
        )
        med_sec_ibi = float(np.median(sec_ibis)) if sec_ibis.size > 0 else 0.0
        mad_sec_ibi = (
            float(np.median(np.abs(sec_ibis - med_sec_ibi)))
            if sec_ibis.size > 0
            else 0.0
        )
        sec_inlier_frac = (
            float(np.mean(np.abs(sec_ibis - med_sec_ibi) <= 0.005))
            if sec_ibis.size > 0
            else 0.0
        )
        sec_doubled = False
        if (
            sec_bt.size >= 16
            and sec_ibis.size >= 15
            and mad_sec_ibi <= 0.003
            and sec_inlier_frac >= 0.85
            and sec_dur >= 15.0
            and 60.0 <= sec_bpm <= 110.0
        ):
            sec_doubled = should_double_halftime_track(
                sec_bpm,
                onset_env,
                env_times,
                highband_cache,
                y,
                sr,
                t_lo=float(sec_bt[0]) - 0.02,
                t_hi=float(sec_bt[-1]) + 0.02,
            )

        if sec_doubled:
            any_doubled = True
            doubled_bt = np.empty(2 * sec_bt.size - 1, dtype=np.float64)
            doubled_bt[0::2] = sec_bt
            doubled_bt[1::2] = 0.5 * (sec_bt[:-1] + sec_bt[1:])
            new_bt_parts.append(doubled_bt)
            if sec_db.size > 0:
                new_db_parts.append(align_section_downbeats(doubled_bt, sec_db))
        else:
            new_bt_parts.append(sec_bt)
            if sec_db.size > 0:
                new_db_parts.append(sec_db)

    if not any_doubled:
        return beat_grid

    merged_bt = beat_grid_mod.clean_beat_times(np.concatenate(new_bt_parts))
    if merged_bt.size < 2:
        return beat_grid
    merged_db = (
        beat_grid_mod.clean_beat_times(np.concatenate(new_db_parts))
        if new_db_parts
        else np.zeros(0, dtype=np.float64)
    )
    return beat_grid_mod.BeatGrid(
        beat_times=merged_bt,
        downbeat_times=merged_db,
        bpm=beat_grid_mod.robust_bpm_from_beats(merged_bt),
        tracker=beat_grid.tracker,
    )


def _align_halved_downbeats(
    halved_bt: np.ndarray,
    orig_db: np.ndarray,
    *,
    inlier_tol_sec: float = 0.035,
) -> np.ndarray:
    """Align existing downbeats to the dominant mod-4 bar phase on ``halved_bt``."""
    if orig_db.size == 0 or halved_bt.size == 0:
        return np.zeros(0, dtype=np.float64)
    idx_hi = np.searchsorted(halved_bt, orig_db, side="left")
    idx_lo = np.clip(idx_hi - 1, 0, halved_bt.size - 1)
    idx_hi = np.clip(idx_hi, 0, halved_bt.size - 1)
    err_lo = np.abs(orig_db - halved_bt[idx_lo])
    err_hi = np.abs(orig_db - halved_bt[idx_hi])
    nearest = np.where(err_hi < err_lo, idx_hi, idx_lo)
    min_err = np.minimum(err_lo, err_hi)
    valid = nearest[min_err <= float(inlier_tol_sec)]
    if valid.size == 0:
        return halved_bt[::4]
    counts = np.bincount(np.mod(valid, 4), minlength=4)
    bar_phase = int(np.argmax(counts))
    return halved_bt[bar_phase::4]


def maybe_halve_doubletime_from_onset_envelope(
    beat_grid: beat_grid_mod.BeatGrid,
    onset_env: np.ndarray,
    env_times: np.ndarray,
    *,
    y: np.ndarray | None = None,
    sr: int | None = None,
) -> beat_grid_mod.BeatGrid:
    """Halve a steady 2× double-time beat grid when attacks occupy one parity.

    Neural beat trackers occasionally lock onto ``2×`` tempo (e.g., ``210 BPM``
    on a ``105 BPM`` hip-hop groove), placing alternating beats on weak 8th-note
    positions between real transients. This guard halves a constant-BPM grid in
    ``[180, 250] BPM`` (so the halved pulse lands in the core ``[90, 125] BPM``
    zone rather than halving valid ``160 BPM`` tracks to ``80 BPM``) only when
    all orthogonal acoustic checks concur:

    1. Half-tempo comb contrast decisively exceeds full-tempo contrast
       (``>= max(2.0, 1.25 * cur_ratio)``).
    2. Full-band even/odd beat attack parity is strongly asymmetric
       (``min / max <= 0.45``).
    3. Half-beat comb peak relative to main beat at ``0.5 * bpm`` is ``<= 0.55``.
    4. When ``y`` and ``sr`` are provided, low-band (``<= 200 Hz``) kick/bass
       even/odd parity confirms the same dominant parity with ``ratio <= 0.55``.
    5. Across active song quarters, at least 3 quarters (and ``>= 75%`` of active
       quarters) agree on the same dominant parity with ``q_ratio <= 0.60``.

    Args:
        beat_grid: Input :class:`BeatGrid`.
        onset_env: 1-D attack-onset envelope array.
        env_times: 1-D timestamp grid corresponding to ``onset_env``.
        y: Optional mono audio waveform for ``<= 200 Hz`` kick/bass verification.
        sr: Optional audio sample rate paired with ``y``.

    Returns:
        Halved :class:`BeatGrid` on the dominant beat parity, or ``beat_grid``
        unchanged when any guard rejects halving.
    """
    bt = np.asarray(beat_grid.beat_times, dtype=np.float64).reshape(-1)
    if bt.size < 16 or env_times.size < 64:
        return beat_grid
    ibis = np.diff(bt)
    if float(np.max(ibis) - np.min(ibis)) > 0.005:
        return beat_grid
    dur = float(env_times[-1])
    cur_bpm = float(beat_grid.bpm)
    if dur < 20.0 or not (DOUBLETIME_MIN_BPM <= cur_bpm <= DOUBLETIME_MAX_BPM):
        return beat_grid
    dt = float(env_times[1] - env_times[0])
    if dt <= 0.0:
        return beat_grid

    half_bpm = 0.5 * cur_bpm
    cur_ratio, _, _, _ = lattice_core.onset_comb_score(
        onset_env, env_times, dt, cur_bpm, dur, check_quarters=False
    )
    half_ratio, _, _, _ = lattice_core.onset_comb_score(
        onset_env, env_times, dt, half_bpm, dur, check_quarters=False
    )
    if half_ratio < max(
        DOUBLETIME_MIN_HALF_COMB_RATIO, DOUBLETIME_MIN_HALF_COMB_GAIN * cur_ratio
    ):
        return beat_grid

    acc_half, _ = lattice_core.onset_comb_profile(onset_env, env_times, dt, half_bpm)
    n_bins = acc_half.size
    b0 = int(np.argmax(acc_half))
    b_half = (b0 + n_bins // 2) % n_bins
    half_win = max(float(acc_half[(b_half + d) % n_bins]) for d in (-2, -1, 0, 1, 2))
    full_comb_ratio = half_win / max(float(acc_half[b0]), 1e-6)
    if full_comb_ratio > DOUBLETIME_MAX_FULL_COMB_HALF_RATIO:
        return beat_grid

    in_range = (bt >= float(env_times[0])) & (bt <= dur)
    bt_in = bt[in_range]
    if bt_in.size < 12:
        return beat_grid
    even_e = float(np.mean(np.interp(bt_in[0::2], env_times, onset_env)))
    odd_e = float(np.mean(np.interp(bt_in[1::2], env_times, onset_env)))
    parity_ratio = min(even_e, odd_e) / max(even_e, odd_e, 1e-9)
    if parity_ratio > DOUBLETIME_MAX_PARITY_RATIO:
        return beat_grid
    dom_parity = 0 if even_e >= odd_e else 1

    if y is not None and sr is not None:
        env_lo, t_lo = onset_envelope.compute_lowband_onset_envelope(y, int(sr))
        if t_lo.size >= 64:
            lo_in = (bt >= float(t_lo[0])) & (bt <= float(t_lo[-1]))
            bt_lo = bt[lo_in]
            if bt_lo.size >= 12:
                lo_even = float(np.mean(np.interp(bt_lo[0::2], t_lo, env_lo)))
                lo_odd = float(np.mean(np.interp(bt_lo[1::2], t_lo, env_lo)))
                lo_dom = 0 if lo_even >= lo_odd else 1
                lo_ratio = min(lo_even, lo_odd) / max(lo_even, lo_odd, 1e-9)
                if (
                    lo_dom != dom_parity
                    or lo_ratio > DOUBLETIME_MAX_LOWBAND_PARITY_RATIO
                ):
                    return beat_grid

    mean_env = float(np.mean(onset_env))
    n_active_q = 0
    n_agree_q = 0
    for qi in range(4):
        t0_q = qi * dur / 4.0
        t1_q = (qi + 1) * dur / 4.0
        q_env_mask = (env_times >= t0_q) & (env_times < t1_q)
        if not np.any(q_env_mask):
            continue
        if mean_env > 1e-12 and float(np.mean(onset_env[q_env_mask])) < 0.15 * mean_env:
            continue
        q_idxs = np.where((bt >= t0_q) & (bt < t1_q) & in_range)[0]
        q_even_idxs = q_idxs[q_idxs % 2 == 0]
        q_odd_idxs = q_idxs[q_idxs % 2 == 1]
        if q_even_idxs.size < 2 or q_odd_idxs.size < 2:
            continue
        n_active_q += 1
        q_ev = float(np.mean(np.interp(bt[q_even_idxs], env_times, onset_env)))
        q_od = float(np.mean(np.interp(bt[q_odd_idxs], env_times, onset_env)))
        q_dom = 0 if q_ev >= q_od else 1
        q_ratio = min(q_ev, q_od) / max(q_ev, q_od, 1e-9)
        if q_dom == dom_parity and q_ratio <= DOUBLETIME_MAX_QUARTER_PARITY_RATIO:
            n_agree_q += 1

    if (
        n_active_q < 3
        or n_agree_q < 3
        or float(n_agree_q) / float(n_active_q) < DOUBLETIME_MIN_QUARTER_MATCH_FRAC
    ):
        return beat_grid

    # bt.size >= 16 above guarantees halved_bt.size >= 8.
    halved_bt = bt[dom_parity::2]
    orig_db = np.asarray(beat_grid.downbeat_times, dtype=np.float64).reshape(-1)
    halved_db = _align_halved_downbeats(halved_bt, orig_db)
    return beat_grid_mod.BeatGrid(
        beat_times=halved_bt,
        downbeat_times=halved_db,
        bpm=beat_grid_mod.robust_bpm_from_beats(halved_bt),
        tracker=beat_grid.tracker,
    )


__all__ = [
    "align_section_downbeats",
    "maybe_double_halftime_from_onset_envelope",
    "maybe_halve_doubletime_from_onset_envelope",
    "should_double_halftime_track",
    "should_double_halftime_window",
    "two_beat_highband_symmetry",
]
