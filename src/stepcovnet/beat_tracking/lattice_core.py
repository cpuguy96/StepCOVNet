"""Core beat-lattice primitives: IBI folding, segmentation, combs, and grid building."""

from __future__ import annotations

import numpy as np

from stepcovnet.beat_tracking import beat_grid as beat_grid_mod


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
    bins = (
        np.floor(np.mod(env_times, ibi) / ibi * n_bins + 1e-9).astype(np.int64) % n_bins
    )
    counts = np.maximum(1, np.bincount(bins, minlength=n_bins))
    acc = np.bincount(bins, weights=onset_env, minlength=n_bins) / counts
    acc_s = 0.5 * acc + 0.25 * np.roll(acc, 1) + 0.25 * np.roll(acc, -1)
    return acc_s, ibi


def quarter_comb_stats(
    onset_env: np.ndarray,
    env_times: np.ndarray,
    ibi: float,
    n_bins: int,
    best_bin: int,
    anchor: float,
    dur: float,
    *,
    skip_silent: bool = False,
    min_q_ratio: float = 0.0,
) -> tuple[int, int, float]:
    """Compute aligned quarter count and minimum quarter contrast across 4 quarters.

    Args:
        onset_env: 1-D attack-onset envelope array.
        env_times: 1-D timestamp grid corresponding to ``onset_env``.
        ibi: Candidate inter-beat interval in seconds.
        n_bins: Number of phase bins per beat in the comb profile.
        best_bin: Argmax bin index from the full-track comb profile.
        anchor: Full-track comb peak phase offset in seconds.
        dur: Total track duration in seconds.
        skip_silent: When True, exclude near-silent breakdown quarters from counts.
        min_q_ratio: Minimum per-quarter peak-to-mean contrast required to count
            a quarter as rhythmically aligned (blocks flat non-silent breakdowns).

    Returns:
        Tuple ``(n_active_quarters, quarters_aligned, min_quarter_ratio)``.
    """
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
        bq = (
            np.floor(np.mod(env_times[m_q], ibi) / ibi * n_bins + 1e-9).astype(np.int64)
            % n_bins
        )
        cq = np.maximum(1, np.bincount(bq, minlength=n_bins))
        aq = np.bincount(bq, weights=onset_env[m_q], minlength=n_bins) / cq
        aq_s = 0.5 * aq + 0.25 * np.roll(aq, 1) + 0.25 * np.roll(aq, -1)
        q_ratio = float(aq_s[best_bin]) / max(float(np.mean(aq_s)), 1e-6)
        q_ratios.append(q_ratio)
        pk = (int(np.argmax(aq_s)) + 0.5) / n_bins * ibi
        diff = abs(((pk - anchor + 0.5 * ibi) % ibi) - 0.5 * ibi)
        if diff <= 0.015 and q_ratio >= min_q_ratio:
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
    _, q_ok, min_q = quarter_comb_stats(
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


__all__ = [
    "build_regularized_beat_grid",
    "fold_ibi_to_bpm_range",
    "octave_folded_ibi_dist",
    "onset_comb_profile",
    "onset_comb_score",
    "optimal_attack_shift_sec",
    "quarter_comb_stats",
    "segment_beats_by_tempo",
]
