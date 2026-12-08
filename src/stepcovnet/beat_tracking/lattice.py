"""Comb-based tempo refinement, halftone doubling, and beat-to-onset snapping."""

from __future__ import annotations

import numpy as np

from stepcovnet import constants
from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.beat_tracking import onset_envelope


def fold_ibi_to_bpm_range(
    ibi: float,
    *,
    min_bpm: float = 110.0,
    max_bpm: float = 240.0,
) -> float:
    """Fold an inter-beat interval by powers of 2 into ``[min_bpm, max_bpm]``.

    Args:
        ibi: Raw inter-beat interval in seconds.
        min_bpm: Lower tempo bound in BPM.
        max_bpm: Upper tempo bound in BPM.

    Returns:
        Octave-folded inter-beat interval in seconds.
    """
    x = float(ibi)
    while x > 1e-6 and 60.0 / x > float(max_bpm):
        x *= 2.0
    while x > 1e-6 and 60.0 / x < float(min_bpm):
        x *= 0.5
    return x


def octave_folded_ibi_dist(ibi_a: float, ibi_b: float) -> float:
    """Return minimum relative distance between ``ibi_a`` and power-of-2 multiples of ``ibi_b``.

    Args:
        ibi_a: First inter-beat interval in seconds.
        ibi_b: Reference inter-beat interval in seconds.

    Returns:
        Non-negative relative error to the nearest ``{0.25, 0.5, 1, 2, 4}`` multiple.
    """
    if ibi_b <= 1e-6:
        return 1.0
    ratio = float(ibi_a) / float(ibi_b)
    return min(abs(ratio - m) / m for m in (0.25, 0.5, 1.0, 2.0, 4.0))


def segment_beats_by_tempo(
    bt: np.ndarray,
    *,
    rel_tol: float = 0.06,
    min_section_beats: int = 16,
    octave_folded: bool = True,
) -> list[tuple[int, int]]:
    """Partition beat indices into contiguous constant-tempo sections.

    Smooths inter-beat intervals with a median filter so isolated 1–2 beat
    tracker glitches do not trigger spurious splits, groups adjacent intervals
    within ``rel_tol`` of the section median, merges adjacent runs with
    matching tempo (modulo power-of-2 octaves when ``octave_folded`` is True),
    and absorbs transient runs shorter than ``min_section_beats`` into the
    closer neighboring tempo.

    Args:
        bt: Strictly increasing 1D float64 beat timestamps in seconds.
        rel_tol: Fractional IBI change threshold to start a new tempo section.
        min_section_beats: Minimum beat count for a standalone tempo section.
        octave_folded: When True (default), fold ``0.5× / 2×`` octave flickers
            before smoothing and compare section tempos modulo powers of 2 so
            tracker octave switches inside one medley section do not split it.

    Returns:
        List of non-overlapping ``(start_idx, end_idx)`` half-open index slices
        covering ``[0, bt.size)``.
    """
    n = int(bt.size)
    if n < max(4, int(min_section_beats)):
        return [(0, n)]
    raw_ibis = np.diff(bt)
    ibis = (
        np.asarray(
            [fold_ibi_to_bpm_range(float(x)) for x in raw_ibis], dtype=np.float64
        )
        if octave_folded
        else raw_ibis
    )
    radius = 4 if octave_folded else 3
    smooth = np.empty_like(ibis)
    for i in range(ibis.size):
        lo = max(0, i - radius)
        hi = min(ibis.size, i + radius + 1)
        smooth[i] = float(np.median(ibis[lo:hi]))

    def _dist(a: float, b: float) -> float:
        if octave_folded:
            return octave_folded_ibi_dist(a, b)
        return abs(a - b) / max(b, 1e-6)

    runs: list[list[int]] = []
    start = 0
    ref = float(smooth[0])
    for i in range(1, smooth.size):
        if _dist(float(smooth[i]), ref) > float(rel_tol):
            runs.append([start, i])
            start = i
            ref = float(smooth[i])
        elif (i - start) % 4 == 0:
            ref = float(np.median(smooth[start : i + 1]))
    runs.append([start, int(smooth.size)])

    changed = True
    while changed and len(runs) > 1:
        changed = False
        if octave_folded:
            for k in range(len(runs) - 1):
                m1 = float(np.median(ibis[runs[k][0] : runs[k][1]]))
                m2 = float(np.median(ibis[runs[k + 1][0] : runs[k + 1][1]]))
                if _dist(m1, m2) <= float(rel_tol):
                    runs[k][1] = runs[k + 1][1]
                    runs.pop(k + 1)
                    changed = True
                    break
            if changed:
                continue
        lengths = [r[1] - r[0] + 1 for r in runs]
        min_idx = int(np.argmin(lengths))
        if lengths[min_idx] < int(min_section_beats):
            r_lo, r_hi = runs[min_idx]
            r_med = float(np.median(ibis[r_lo:r_hi])) if r_hi > r_lo else 0.5
            left_diff = (
                _dist(
                    r_med,
                    float(np.median(ibis[runs[min_idx - 1][0] : runs[min_idx - 1][1]])),
                )
                if min_idx > 0
                else float("inf")
            )
            right_diff = (
                _dist(
                    r_med,
                    float(np.median(ibis[runs[min_idx + 1][0] : runs[min_idx + 1][1]])),
                )
                if min_idx + 1 < len(runs)
                else float("inf")
            )
            if left_diff <= right_diff:
                runs[min_idx - 1][1] = runs[min_idx][1]
            else:
                runs[min_idx + 1][0] = runs[min_idx][0]
            runs.pop(min_idx)
            changed = True

    sections: list[tuple[int, int]] = []
    for idx, (s, _e_incl) in enumerate(runs):
        e_excl = runs[idx + 1][0] if idx + 1 < len(runs) else n
        if e_excl > s:
            sections.append((s, e_excl))
    return sections if sections else [(0, n)]


def optimal_attack_shift_sec(
    bt: np.ndarray,
    onset_env: np.ndarray,
    env_times: np.ndarray,
    shifts_sec: np.ndarray,
    max_shift_sec: float,
) -> float:
    """Find the scalar shift maximizing attack-onset energy on ``bt``.

    Uses the mean attack-onset energy across interior beats, switching to a
    mean+median consensus when outlier spikes or localized phase splices pull
    the mean peak more than ``2.5 ms`` away from the median peak.

    Args:
        bt: 1-D array of beat timestamps in seconds.
        onset_env: 1-D attack-onset envelope values.
        env_times: 1-D timestamp grid corresponding to ``onset_env``.
        shifts_sec: Candidate scalar time shifts in seconds to evaluate.
        max_shift_sec: Maximum absolute shift margin used to select interior beats.

    Returns:
        Optimal shift in seconds from ``shifts_sec``.
    """
    env_end = float(env_times[-1])
    interior = bt[(bt >= max_shift_sec) & (bt <= env_end - max_shift_sec)]
    score_bt = interior if interior.size > 0 else bt
    shifts = np.asarray(shifts_sec, dtype=np.float64).reshape(-1)
    if shifts.size == 0 or score_bt.size == 0:
        return 0.0
    vals = np.interp(score_bt[None, :] + shifts[:, None], env_times, onset_env)
    mean_scores = np.mean(vals, axis=1)
    mean_max = float(np.max(mean_scores))
    if mean_max <= 1e-12:
        return float(shifts[0])
    sh_mean = float(shifts[int(np.argmax(mean_scores))])
    med_scores = np.median(vals, axis=1)
    med_max = float(np.max(med_scores))
    if med_max <= 1e-12:
        return sh_mean
    sh_med = float(shifts[int(np.argmax(med_scores))])
    if abs(sh_mean - sh_med) <= 0.0025:
        return sh_mean
    combined = 0.5 * (mean_scores / mean_max) + 0.5 * (med_scores / med_max)
    return float(shifts[int(np.argmax(combined))])


def onset_comb_profile(
    onset_env: np.ndarray,
    env_times: np.ndarray,
    dt: float,
    bpm: float,
) -> tuple[np.ndarray, float]:
    """Fold an onset envelope modulo ``60 / bpm`` and apply 3-bin smoothing.

    Args:
        onset_env: 1-D attack-onset envelope array.
        env_times: 1-D timestamp grid corresponding to ``onset_env``.
        dt: Frame spacing of ``env_times`` in seconds.
        bpm: Candidate constant tempo in beats per minute.

    Returns:
        Tuple ``(smoothed_profile, ibi_sec)``.
    """
    ibi = 60.0 / max(float(bpm), 1e-6)
    n_bins = max(16, int(round(ibi / max(dt, 1e-6))))
    bins = np.clip(
        (np.mod(env_times, ibi) / ibi * n_bins).astype(np.int64), 0, n_bins - 1
    )
    counts = np.maximum(1, np.bincount(bins, minlength=n_bins))
    acc = np.bincount(bins, weights=onset_env, minlength=n_bins) / counts
    acc_s = 0.5 * acc + 0.25 * np.roll(acc, 1) + 0.25 * np.roll(acc, -1)
    return acc_s, ibi


def _quarter_comb_stats(
    onset_env: np.ndarray,
    env_times: np.ndarray,
    ibi: float,
    n_bins: int,
    best_bin: int,
    anchor: float,
    dur: float,
    *,
    skip_silent: bool = False,
) -> tuple[int, int, float]:
    """Compute aligned quarter count and minimum quarter contrast across 4 quarters."""
    mean_env = float(np.mean(onset_env)) if skip_silent else 0.0
    n_active = 0
    q_ok = 0
    q_ratios: list[float] = []
    for qi in range(4):
        m_q = (env_times >= qi * dur / 4.0) & (env_times < (qi + 1) * dur / 4.0)
        if not np.any(m_q):
            continue
        if (
            skip_silent
            and mean_env > 1e-12
            and float(np.mean(onset_env[m_q])) < 0.15 * mean_env
        ):
            continue
        n_active += 1
        bq = np.clip(
            (np.mod(env_times[m_q], ibi) / ibi * n_bins).astype(np.int64),
            0,
            n_bins - 1,
        )
        cq = np.maximum(1, np.bincount(bq, minlength=n_bins))
        aq = np.bincount(bq, weights=onset_env[m_q], minlength=n_bins) / cq
        aq_s = 0.5 * aq + 0.25 * np.roll(aq, 1) + 0.25 * np.roll(aq, -1)
        q_ratios.append(float(aq_s[best_bin]) / max(float(np.mean(aq_s)), 1e-6))
        pk = (int(np.argmax(aq_s)) + 0.5) / n_bins * ibi
        diff = abs(((pk - anchor + 0.5 * ibi) % ibi) - 0.5 * ibi)
        if diff <= 0.015:
            q_ok += 1
    return n_active, q_ok, min(q_ratios) if q_ratios else 0.0


def onset_comb_score(
    onset_env: np.ndarray,
    env_times: np.ndarray,
    dt: float,
    bpm: float,
    dur: float,
    *,
    check_quarters: bool = True,
) -> tuple[float, float, int, float]:
    """Score phase-coherent comb alignment of an onset envelope at ``bpm``.

    Args:
        onset_env: 1-D attack-onset envelope array.
        env_times: 1-D timestamp grid corresponding to ``onset_env``.
        dt: Frame spacing of ``env_times`` in seconds.
        bpm: Candidate constant tempo in beats per minute.
        dur: Total duration of ``env_times`` in seconds.
        check_quarters: When True, also measure peak phase agreement and
            peak-to-mean contrast across all four track quarters.

    Returns:
        Tuple ``(peak_to_mean_ratio, anchor_sec, quarters_aligned, min_quarter_ratio)``.
    """
    acc_s, ibi = onset_comb_profile(onset_env, env_times, dt, bpm)
    n_bins = acc_s.size
    best_bin = int(np.argmax(acc_s))
    ratio = float(acc_s[best_bin]) / max(float(np.mean(acc_s)), 1e-6)
    anchor = (best_bin + 0.5) / n_bins * ibi
    if not check_quarters:
        return ratio, anchor, 0, 0.0
    _, q_ok, min_q = _quarter_comb_stats(
        onset_env, env_times, ibi, n_bins, best_bin, anchor, dur, skip_silent=False
    )
    return ratio, anchor, q_ok, min_q


def build_regularized_beat_grid(
    beat_grid: beat_grid_mod.BeatGrid,
    ibi: float,
    anchor: float,
    *,
    audio_duration_sec: float | None = None,
    inlier_tol_sec: float = 0.035,
) -> beat_grid_mod.BeatGrid:
    """Build a uniform-BPM :class:`BeatGrid` with mod-4 downbeat bar alignment.

    Args:
        beat_grid: Source :class:`BeatGrid` supplying fallback range, downbeats,
            and tracker name.
        ibi: Inter-beat interval in seconds.
        anchor: Lattice origin timestamp in seconds.
        audio_duration_sec: Optional audio length to extend beats through quiet endings.
        inlier_tol_sec: Tolerance in seconds when aligning ``beat_grid.downbeat_times``.

    Returns:
        Uniform-BPM :class:`BeatGrid` spanning ``[0, end_time]``.
    """
    bt = np.asarray(beat_grid.beat_times, dtype=np.float64).reshape(-1)
    bt_end = float(bt[-1]) if bt.size > 0 else 0.0
    end_time = (
        max(bt_end, float(audio_duration_sec) - 0.5 * ibi)
        if audio_duration_sec is not None and audio_duration_sec > 0.0
        else bt_end
    )
    k_start = int(np.ceil(-anchor / ibi))
    k_end = int(np.floor((end_time - anchor) / ibi))
    if k_end - k_start < 1:
        return beat_grid
    ks = np.arange(k_start, k_end + 1, dtype=np.int64)
    reg_beats = anchor + ks.astype(np.float64) * ibi

    db = np.asarray(beat_grid.downbeat_times, dtype=np.float64).reshape(-1)
    if db.size > 0:
        db_k = np.rint((db - anchor) / ibi).astype(np.int64)
        db_resid = np.abs(db - (anchor + db_k * ibi))
        valid_db_k = db_k[db_resid <= float(inlier_tol_sec)]
        if valid_db_k.size > 0:
            counts = np.bincount(np.mod(valid_db_k, 4), minlength=4)
            bar_phase = int(np.argmax(counts))
            reg_downbeats = reg_beats[np.mod(ks, 4) == bar_phase]
        else:
            reg_downbeats = reg_beats[::4]
    else:
        reg_downbeats = np.zeros(0, dtype=np.float64)

    return beat_grid_mod.BeatGrid(
        beat_times=reg_beats,
        downbeat_times=reg_downbeats,
        bpm=60.0 / max(ibi, 1e-6),
        tracker=beat_grid.tracker,
    )


def refine_constant_bpm_from_onset_envelope(
    beat_grid: beat_grid_mod.BeatGrid,
    onset_env: np.ndarray,
    env_times: np.ndarray,
) -> beat_grid_mod.BeatGrid:
    """Correct sub-BPM tracker drift via phase-coherent onset-envelope comb search.

    Only overrides ``beat_grid`` when a candidate constant tempo within
    ``±2.5%`` aligns consistently across all four quarters of the audio with a
    decisive improvement in comb contrast.

    Args:
        beat_grid: Input :class:`BeatGrid`.
        onset_env: 1-D attack-onset envelope array.
        env_times: 1-D timestamp grid corresponding to ``onset_env``.

    Returns:
        Refined constant-BPM :class:`BeatGrid`, or ``beat_grid`` unchanged.
    """
    bt = np.asarray(beat_grid.beat_times, dtype=np.float64).reshape(-1)
    if bt.size < 16 or env_times.size < 64:
        return beat_grid
    dur = float(env_times[-1])
    cur_bpm = float(beat_grid.bpm)
    if dur < 20.0 or not (60.0 <= cur_bpm <= 250.0):
        return beat_grid
    dt = float(env_times[1] - env_times[0])
    if dt <= 0.0:
        return beat_grid

    cur_ratio, _, _, _ = onset_comb_score(
        onset_env, env_times, dt, cur_bpm, dur, check_quarters=False
    )
    lo = max(60.0, cur_bpm * 0.975)
    hi = min(260.0, cur_bpm * 1.025)
    best_c_ratio, best_c_bpm = cur_ratio, cur_bpm
    for b in np.arange(lo, hi + 1e-6, 0.05):
        r, _, _, _ = onset_comb_score(
            onset_env, env_times, dt, float(b), dur, check_quarters=False
        )
        if r > best_c_ratio:
            best_c_ratio, best_c_bpm = r, float(b)

    best_f_ratio, best_f_bpm = best_c_ratio, best_c_bpm
    for b in np.arange(best_c_bpm - 0.08, best_c_bpm + 0.081, 0.005):
        r, _, _, _ = onset_comb_score(
            onset_env, env_times, dt, float(b), dur, check_quarters=False
        )
        if r > best_f_ratio:
            best_f_ratio, best_f_bpm = r, float(b)

    int_bpm = float(round(best_f_bpm))
    if int_bpm >= 60.0 and abs(best_f_bpm - int_bpm) <= 0.03:
        int_ratio, _, _, _ = onset_comb_score(
            onset_env, env_times, dt, int_bpm, dur, check_quarters=False
        )
        if int_ratio >= 0.97 * best_f_ratio:
            best_f_bpm = int_bpm

    best_ratio, best_anchor, best_q_ok, best_min_q = onset_comb_score(
        onset_env, env_times, dt, best_f_bpm, dur, check_quarters=True
    )
    acc_best, ibi_best = onset_comb_profile(onset_env, env_times, dt, best_f_bpm)
    n_active_q, active_q_ok, active_min_q = _quarter_comb_stats(
        onset_env,
        env_times,
        ibi_best,
        acc_best.size,
        int(np.argmax(acc_best)),
        best_anchor,
        dur,
        skip_silent=True,
    )
    ibis = np.diff(bt)
    is_jittery_single_tempo = False
    if ibis.size > 0 and float(np.max(ibis) - np.min(ibis)) > 0.005:
        sections = segment_beats_by_tempo(
            bt,
            rel_tol=0.07,
            min_section_beats=min(24, max(12, int(bt.size) // 16)),
        )
        is_jittery_single_tempo = len(sections) <= 1

    quarters_ok = (best_q_ok == 4 and best_min_q >= 2.0) or (
        n_active_q >= 3 and active_q_ok == n_active_q and active_min_q >= 2.0
    )
    tempo_gain_ok = (
        abs(best_f_bpm - cur_bpm) > 0.015 and best_ratio >= max(3.0, cur_ratio * 1.25)
    ) or (is_jittery_single_tempo and best_ratio >= max(3.0, cur_ratio))
    if not (quarters_ok and tempo_gain_ok):
        return beat_grid

    return build_regularized_beat_grid(
        beat_grid,
        60.0 / best_f_bpm,
        best_anchor,
        audio_duration_sec=dur,
    )


def _two_beat_highband_symmetry(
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
    acc2, _ = onset_comb_profile(env_hi, t_hi_sec, dt_hi, 0.5 * cur_bpm)
    n2 = acc2.size
    if n2 < 16:
        return 0.0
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


def _should_double_halftime_window(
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

    acc_s, _ = onset_comb_profile(sec_env, sec_times, dt, cur_bpm)
    n_bins = acc_s.size
    b0 = int(np.argmax(acc_s))
    b_half = (b0 + n_bins // 2) % n_bins
    half_win = max(float(acc_s[(b_half + d) % n_bins]) for d in (-2, -1, 0, 1, 2))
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
                acc_hi, _ = onset_comb_profile(env_hi, t_hi_sec, dt_hi, cur_bpm)
                nb_hi = acc_hi.size
                bh_hi = (int(round(b0 * nb_hi / n_bins)) + nb_hi // 2) % nb_hi
                h_bh = max(
                    float(acc_hi[(bh_hi + d) % nb_hi]) for d in (-2, -1, 0, 1, 2)
                )
                h_max = float(np.max(acc_hi))
                h_med = float(np.median(acc_hi))
                # Eliminate the 95 BPM 0.97 step cliff: allow h_bh/h_max >= 0.78
                # up to 110 BPM when >2 kHz off-beat prominence (>= 1.8x median)
                # is backed by 2-beat bar symmetry (>= 0.80), blocking genuine
                # 95-110 BPM 4/4 kick/snare + 8th-hat tracks.
                min_med_mult = 1.5 if cur_bpm <= 95.0 else 1.8
                if (
                    h_max > 1e-6
                    and (h_bh / h_max) >= 0.78
                    and h_bh > min_med_mult * h_med
                ):
                    if cur_bpm <= 95.0:
                        return True
                    if (
                        _two_beat_highband_symmetry(
                            env_hi, t_hi_sec, dt_hi, cur_bpm, b0, n_bins
                        )
                        >= 0.80
                    ):
                        return True
    return False


def _should_double_halftime_track(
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
    """Evaluate half-time doubling globally and across active rhythmic windows."""
    if _should_double_halftime_window(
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
            if _should_double_halftime_window(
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


def _align_section_downbeats(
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
    if ibis.size < 15:
        return beat_grid

    highband_cache: list[tuple[np.ndarray, np.ndarray]] = []
    if float(np.max(ibis) - np.min(ibis)) <= 0.005:
        dur = float(env_times[-1])
        cur_bpm = float(beat_grid.bpm)
        if dur < 20.0 or not (60.0 <= cur_bpm <= 110.0):
            return beat_grid
        if not _should_double_halftime_track(
            cur_bpm, onset_env, env_times, highband_cache, y, sr
        ):
            return beat_grid
        ibi_2x = 60.0 / (2.0 * cur_bpm)
        return build_regularized_beat_grid(
            beat_grid,
            ibi_2x,
            float(bt[0]),
            audio_duration_sec=dur,
        )

    sections = segment_beats_by_tempo(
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
            and _should_double_halftime_track(
                cur_bpm, onset_env, env_times, highband_cache, y, sr
            )
        ):
            return build_regularized_beat_grid(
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
            sec_doubled = _should_double_halftime_track(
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
                new_db_parts.append(_align_section_downbeats(doubled_bt, sec_db))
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


def snap_beats_to_onsets(
    beat_grid: beat_grid_mod.BeatGrid,
    audio_path: str,
    *,
    max_shift_ms: float = 35.0,
    step_ms: float = 0.5,
    per_section: bool = True,
    refine_tempo: bool = True,
) -> beat_grid_mod.BeatGrid:
    """Align beats to audio attacks via global (steady) or per-section phase snap.

    Neural beat trackers trained on MIR beat annotations often sit ~15–30 ms
    behind sharp percussive attack transients expected by rhythm-game charts.
    For steady-tempo tracks, this searches a single scalar shift
    ``delta in [-max_shift_ms, +max_shift_ms]`` maximizing mean zero-lag
    attack-onset strength without altering inter-beat spacing. For
    variable-tempo tracks and medleys (when ``per_section`` is True), each
    piecewise-constant tempo section is snapped independently so phase jumps
    across mid-song BPM switches are corrected cleanly.

    Args:
        beat_grid: Input :class:`BeatGrid`.
        audio_path: Path to the source audio file.
        max_shift_ms: Maximum absolute shift in milliseconds (default ``35.0``).
        step_ms: Grid search resolution in milliseconds (default ``0.5``).
        per_section: When True (default), snap each detected tempo section
            independently on variable-tempo tracks/medleys.
        refine_tempo: When True (default), fix sub-BPM drift and half-time
            octave errors via phase-coherent onset-envelope scoring before snapping.

    Returns:
        New :class:`BeatGrid` shifted onto audio attack transients.
    """
    if max_shift_ms <= 0.0 or step_ms <= 0.0:
        return beat_grid
    y, sr = beat_grid_mod.load_mono_audio_cached(audio_path, sr=constants.TARGET_SR)
    onset_env, env_times = beat_grid_mod.resolve_facade_hook(
        "_compute_attack_onset_envelope", onset_envelope.compute_attack_onset_envelope
    )(y, int(sr))
    if onset_env.size == 0 or float(np.max(onset_env)) <= 0.0:
        return beat_grid

    if refine_tempo:
        beat_grid = refine_constant_bpm_from_onset_envelope(
            beat_grid, onset_env, env_times
        )
        beat_grid = maybe_double_halftime_from_onset_envelope(
            beat_grid, onset_env, env_times, y=y, sr=int(sr)
        )

    max_shift_sec = float(max_shift_ms) / 1000.0
    shifts_sec = (
        np.arange(-max_shift_ms, max_shift_ms + 0.5 * step_ms, step_ms) / 1000.0
    )
    bt = beat_grid.beat_times
    ibis = np.diff(bt)
    is_variable = ibis.size > 0 and float(np.max(ibis) - np.min(ibis)) > 0.005

    if per_section and is_variable:
        sections = segment_beats_by_tempo(bt, rel_tol=0.06, min_section_beats=12)
        if len(sections) > 1:
            new_bt = bt.copy()
            new_db_parts: list[np.ndarray] = []
            db = beat_grid.downbeat_times
            any_shift = False
            for s, e_idx in sections:
                sec_bt = bt[s:e_idx]
                best_shift = optimal_attack_shift_sec(
                    sec_bt, onset_env, env_times, shifts_sec, max_shift_sec
                )
                if abs(best_shift) >= 1e-6:
                    any_shift = True
                new_bt[s:e_idx] = sec_bt + best_shift
                if db.size > 0:
                    t_lo = float(sec_bt[0]) - 1e-4
                    t_hi = (
                        float(bt[e_idx]) - 1e-4
                        if e_idx < bt.size
                        else float(sec_bt[-1]) + 1.0
                    )
                    sec_db = db[(db >= t_lo) & (db < t_hi)] + best_shift
                    sec_db = sec_db[sec_db >= 0.0]
                    if sec_db.size > 0:
                        new_db_parts.append(sec_db)
            if not any_shift:
                return beat_grid
            cleaned_bt = beat_grid_mod.clean_beat_times(new_bt[new_bt >= 0.0])
            if cleaned_bt.size >= 2:
                cleaned_db = (
                    beat_grid_mod.clean_beat_times(np.concatenate(new_db_parts))
                    if new_db_parts
                    else np.zeros(0, dtype=np.float64)
                )
                return beat_grid_mod.BeatGrid(
                    beat_times=cleaned_bt,
                    downbeat_times=cleaned_db,
                    bpm=beat_grid.bpm,
                    tracker=beat_grid.tracker,
                )

    best_shift = optimal_attack_shift_sec(
        bt, onset_env, env_times, shifts_sec, max_shift_sec
    )
    if abs(best_shift) < 1e-6:
        return beat_grid
    raw_beats = beat_grid.beat_times + best_shift
    # Preserve a genuine Beat 0 sitting right at t=0 that shifted slightly
    # negative (within 5 ms), while still dropping stray negative pre-beats.
    raw_beats = np.where((raw_beats < 0.0) & (raw_beats >= -0.005), 0.0, raw_beats)
    kept_beats = raw_beats[raw_beats >= 0.0]
    if kept_beats.size < 2:
        # Preserve strict monotonicity if fewer than 2 non-negative beats remain.
        shift_floor = float(np.min(beat_grid.beat_times))
        applied_shift = max(best_shift, -shift_floor)
        shifted_beats = beat_grid.beat_times + applied_shift
        shifted_downbeats = (
            beat_grid.downbeat_times + applied_shift
            if beat_grid.downbeat_times.size > 0
            else beat_grid.downbeat_times
        )
    else:
        shifted_beats = kept_beats
        raw_db = beat_grid.downbeat_times + best_shift
        raw_db = np.where((raw_db < 0.0) & (raw_db >= -0.005), 0.0, raw_db)
        shifted_downbeats = (
            raw_db[raw_db >= 0.0]
            if beat_grid.downbeat_times.size > 0
            else beat_grid.downbeat_times
        )
    return beat_grid_mod.BeatGrid(
        beat_times=shifted_beats,
        downbeat_times=shifted_downbeats,
        bpm=beat_grid.bpm,
        tracker=beat_grid.tracker,
    )


__all__ = [
    "fold_ibi_to_bpm_range",
    "octave_folded_ibi_dist",
    "segment_beats_by_tempo",
    "optimal_attack_shift_sec",
    "onset_comb_profile",
    "onset_comb_score",
    "build_regularized_beat_grid",
    "refine_constant_bpm_from_onset_envelope",
    "maybe_double_halftime_from_onset_envelope",
    "snap_beats_to_onsets",
]
