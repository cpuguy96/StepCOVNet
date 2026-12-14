"""Octave-aware and outlier-trimmed global lattice fitting."""

from __future__ import annotations

import numpy as np

from stepcovnet.beat_tracking import lattice

__all__ = [
    "choose_musical_octave_and_phase",
    "fit_octave_aware_global_lattice",
    "fit_outlier_trimmed_global_lattice",
    "harmonic_ibi_fraction",
    "has_multiple_steady_tempos",
    "stitch_piecewise_section_seam",
]


def harmonic_ibi_fraction(
    ibis: np.ndarray,
    base_ibi: float,
    *,
    rel_tol: float = 0.12,
) -> float:
    """Return fraction of raw IBIs matching a power-of-2 multiple of ``base_ibi``.

    Args:
        ibis: 1D array of raw inter-beat intervals in seconds.
        base_ibi: Candidate reference inter-beat interval in seconds.
        rel_tol: Maximum relative error from ``{0.25, 0.5, 1, 2, 4} * base_ibi``.

    Returns:
        Fraction of intervals in ``[0.0, 1.0]`` matching a power-of-2 harmonic.
    """
    if ibis.size == 0 or base_ibi <= 1e-6:
        return 0.0
    ratios = ibis / float(base_ibi)
    harmonics = np.asarray([0.25, 0.5, 1.0, 2.0, 4.0], dtype=np.float64)
    rel_err = np.min(
        np.abs(ratios[:, None] - harmonics[None, :]) / harmonics[None, :], axis=1
    )
    return float(np.mean(rel_err <= float(rel_tol)))


def choose_musical_octave_and_phase(
    bt: np.ndarray,
    db: np.ndarray,
    fine_ibi: float,
    fine_anchor: float,
    *,
    max_bpm: float = 250.0,
) -> tuple[float, float]:
    """Fold an ultra-fast fine lattice into ``<= max_bpm`` using beat/downbeat parity.

    Args:
        bt: Raw beat timestamps in seconds.
        db: Raw downbeat timestamps in seconds (may be empty).
        fine_ibi: Fine-lattice inter-beat interval in seconds.
        fine_anchor: Fine-lattice anchor timestamp in seconds.
        max_bpm: Upper bound of the natural musical tempo octave (default ``250.0``).

    Returns:
        Tuple ``(folded_ibi, folded_anchor)`` aligned to the dominant beat parity.
    """
    stride = 1
    while 60.0 / max(fine_ibi * float(stride), 1e-6) > float(max_bpm):
        stride *= 2
    if stride == 1:
        return float(fine_ibi), float(fine_anchor)

    tol = min(0.035, 0.28 * float(fine_ibi))
    scores = np.zeros(stride, dtype=np.float64)
    k_bt = np.rint((bt - fine_anchor) / fine_ibi).astype(np.int64)
    r_bt = np.abs(bt - (fine_anchor + k_bt * fine_ibi))
    valid_bt = k_bt[r_bt <= tol]
    if valid_bt.size > 0:
        for p in range(stride):
            scores[p] += float(np.sum(np.mod(valid_bt, stride) == p))
    if db.size > 0:
        k_db = np.rint((db - fine_anchor) / fine_ibi).astype(np.int64)
        r_db = np.abs(db - (fine_anchor + k_db * fine_ibi))
        valid_db = k_db[r_db <= tol]
        for p in range(stride):
            scores[p] += 4.0 * float(np.sum(np.mod(valid_db, stride) == p))
    best_p = int(np.argmax(scores))
    return float(fine_ibi) * float(stride), float(fine_anchor) + float(best_p) * float(
        fine_ibi
    )


def fit_octave_aware_global_lattice(
    bt: np.ndarray,
    db: np.ndarray,
    *,
    inlier_tol_sec: float = 0.035,
    min_inlier_fraction: float = 0.85,
    min_harmonic_fraction: float = 0.80,
    max_bpm: float = 250.0,
) -> tuple[float, float] | None:
    """Fit a constant-BPM lattice across ``0.5× / 1× / 2×`` tracker octaves.

    Uses progressive span expansion (``2.5 s -> 8 s -> 24 s -> 72 s -> full``)
    to avoid phase-wrapping on long or fast tracks and enforces a power-of-2
    IBI consistency guard so genuine non-harmonic medleys are never collapsed
    into a single tempo.

    Args:
        bt: Raw beat timestamps in seconds.
        db: Raw downbeat timestamps in seconds (may be empty).
        inlier_tol_sec: Maximum beat residual in seconds.
        min_inlier_fraction: Minimum fraction of raw beats on the sub-lattice.
        min_harmonic_fraction: Minimum fraction of raw IBIs matching a power-of-2
            harmonic of the fitted tempo (default ``0.80`` for whole-song fits).
        max_bpm: Upper bound when folding a fine sub-lattice to musical BPM.

    Returns:
        Tuple ``(final_ibi, final_anchor)`` if an octave-consistent lattice
        passes all guards, else ``None``.
    """
    if bt.size < 8:
        return None
    ibis = np.diff(bt)
    q_ibis = [float(np.percentile(ibis, p)) for p in (25, 40, 50, 60, 75)]
    raw_cands: list[float] = []
    for base in q_ibis:
        if base <= 1e-4:
            continue
        for mult in (1.0, 0.5, 0.25):
            ci = base * mult
            bpm_c = 60.0 / max(ci, 1e-6)
            if 60.0 <= bpm_c <= 520.0:
                raw_cands.append(ci)
    # Deduplicate near-identical seeds, preferring coarsest (largest IBI) first.
    raw_cands.sort(reverse=True)
    seeds: list[float] = []
    for ci in raw_cands:
        if not seeds or abs(ci - seeds[-1]) / max(seeds[-1], 1e-6) > 0.015:
            seeds.append(ci)

    best_fit: tuple[float, float, float, float] | None = None
    for seed_ibi in seeds:
        for q in (0.5, 0.25, 0.75):
            anchor_t = float(bt[int(q * (bt.size - 1))])
            cur_ibi = float(seed_ibi)
            ok = True
            for span_sec in (2.5, 8.0, 24.0, 72.0, 1e9):
                local = bt[np.abs(bt - anchor_t) <= span_sec]
                if local.size < 4:
                    local = bt
                k = np.rint((local - anchor_t) / cur_ibi)
                resid = local - (anchor_t + k * cur_ibi)
                tol = min(float(inlier_tol_sec), 0.26 * cur_ibi)
                mask = np.abs(resid) <= tol
                if int(np.sum(mask)) < 4 or np.unique(k[mask]).size < 2:
                    ok = False
                    break
                slope, intercept = np.polyfit(k[mask], local[mask], 1)
                if not (slope > 1e-4 and np.isfinite(slope) and np.isfinite(intercept)):
                    ok = False
                    break
                cur_ibi = float(slope)
                anchor_t = float(intercept)
            if not ok:
                continue

            tol_eval = min(float(inlier_tol_sec), 0.24 * cur_ibi)
            k_all = np.rint((bt - anchor_t) / cur_ibi)
            resid_all = np.abs(bt - (anchor_t + k_all * cur_ibi))
            inlier_mask = resid_all <= tol_eval
            frac = float(np.mean(inlier_mask))
            if frac < float(min_inlier_fraction):
                continue
            med_err = float(np.median(resid_all[inlier_mask]))
            med_limit = (
                min(0.012, 0.08 * cur_ibi)
                if min_harmonic_fraction >= 0.75
                else min(0.015, 0.10 * cur_ibi)
            )
            if med_err > med_limit:
                continue
            # Do not hallucinate a finer 2x/4x sub-lattice unless the raw tracker
            # actually emitted intervals at that finer spacing (prevents doubling
            # noisy single-octave grids like librosa 124 -> 248 BPM).
            if cur_ibi < 0.75 * float(np.median(ibis)) and (
                float(np.mean(ibis <= 1.35 * cur_ibi)) < 0.10
            ):
                continue

            final_ibi, final_anchor = choose_musical_octave_and_phase(
                bt, db, cur_ibi, anchor_t, max_bpm=max_bpm
            )
            if harmonic_ibi_fraction(ibis, final_ibi) < float(min_harmonic_fraction):
                continue
            if (
                best_fit is None
                or frac > best_fit[0] + 0.03
                or (abs(frac - best_fit[0]) <= 0.03 and med_err < best_fit[1] - 0.0005)
            ):
                best_fit = (frac, med_err, final_ibi, final_anchor)

    if best_fit is None:
        return None
    return best_fit[2], best_fit[3]


def _outlier_trimmed_seed_ibis(ibis: np.ndarray) -> tuple[float, list[float]] | None:
    """Extract robust seed IBIs from the tight ``[15..85%]`` median cluster."""
    q15, q85 = np.percentile(ibis, [15.0, 85.0])
    trimmed = ibis[(ibis >= q15) & (ibis <= q85)]
    if trimmed.size < 4:
        return None
    med_trim = float(np.median(trimmed))
    if med_trim <= 1e-4:
        return None
    cluster = trimmed[np.abs(trimmed - med_trim) <= 0.15 * med_trim]
    if cluster.size < max(4, int(0.40 * ibis.size)):
        return None

    med_c = float(np.median(cluster))
    mean_c = float(np.mean(cluster))
    seeds = [med_c]
    if abs(mean_c - med_c) / max(med_c, 1e-6) > 0.001:
        seeds.append(mean_c)
    near_bpm = float(round(60.0 / max(med_c, 1e-6)))
    if near_bpm >= 40.0:
        int_ibi = 60.0 / near_bpm
        if abs(int_ibi - med_c) / max(med_c, 1e-6) <= 0.005:
            seeds.append(int_ibi)
    return med_trim, seeds


def _has_zero_rubato_drift(signed_inliers: np.ndarray, cur_ibi: float) -> bool:
    """Reject drifting/rubato trajectories via quartile and midpoint residual checks."""
    if signed_inliers.size < 8:
        return False
    q_n = max(2, signed_inliers.size // 4)
    early_med = float(np.median(signed_inliers[:q_n]))
    late_med = float(np.median(signed_inliers[-q_n:]))
    mid_slice = signed_inliers[q_n:-q_n]
    mid_med = (
        float(np.median(mid_slice))
        if mid_slice.size > 0
        else 0.5 * (early_med + late_med)
    )
    drift_limit = min(0.035, 0.10 * cur_ibi)
    return (
        abs(late_med - early_med) <= drift_limit
        and abs(mid_med - 0.5 * (early_med + late_med)) <= drift_limit
    )


def _fold_ibi_near_reference(ibi: float, ref_ibi: float) -> float:
    """Fold ``ibi`` by a power of 2 to the octave closest to ``ref_ibi``.

    Args:
        ibi: Raw inter-beat interval in seconds.
        ref_ibi: Reference inter-beat interval in seconds.

    Returns:
        Octave-folded inter-beat interval closest to ``ref_ibi``.
    """
    best = float(ibi)
    best_dist = abs(best - ref_ibi)
    for mult in (0.25, 0.5, 1.0, 2.0, 4.0):
        cand = float(ibi) * mult
        dist = abs(cand - ref_ibi)
        if dist < best_dist:
            best_dist = dist
            best = cand
    return best


def has_multiple_steady_tempos(
    bt: np.ndarray,
    sections: list[tuple[int, int]],
    *,
    octave_aware: bool,
) -> bool:
    """Return True when ``sections`` contain >=2 steady sections at distinct tempos."""
    steady_ibis: list[float] = []
    for s, e_idx in sections:
        sec_bt = bt[s:e_idx]
        if sec_bt.size < 12:
            continue
        sec_ibis = np.diff(sec_bt)
        if sec_ibis.size < 8:
            continue
        med_raw = float(np.median(sec_ibis))
        if med_raw <= 1e-4:
            continue
        if octave_aware:
            ref = lattice.fold_ibi_to_bpm_range(med_raw)
            eval_ibis = np.asarray(
                [_fold_ibi_near_reference(float(x), ref) for x in sec_ibis],
                dtype=np.float64,
            )
            med = float(np.median(eval_ibis))
        else:
            eval_ibis = sec_ibis
            med = med_raw
        iqr_rel = (
            float(np.percentile(eval_ibis, 75.0))
            - float(np.percentile(eval_ibis, 25.0))
        ) / med
        if iqr_rel > 0.15:
            continue
        rep = lattice.fold_ibi_to_bpm_range(med) if octave_aware else med
        if not any(
            (
                lattice.octave_folded_ibi_dist(rep, prev) <= 0.06
                if octave_aware
                else abs(rep - prev) / max(prev, 1e-6) <= 0.06
            )
            for prev in steady_ibis
        ):
            steady_ibis.append(rep)
            if len(steady_ibis) >= 2:
                return True
    return False


def fit_outlier_trimmed_global_lattice(
    bt: np.ndarray,
    *,
    inlier_tol_sec: float = 0.035,
) -> tuple[float, float] | None:
    """Fit a constant-BPM lattice from ``[15..85%]`` trimmed IBIs under jitter or gaps.

    Designed as a fallback when a constant-BPM track has a single long silence
    breakdown gap (``> 3–9 s``) or pervasive ``±20–80 ms`` local jitter that
    fails the strict ``35 ms @ 85%`` gate, while rejecting genuine rubato or
    multi-tempo trajectories via quartile/midpoint phase-drift guards.

    Args:
        bt: Strictly increasing 1D raw beat timestamps in seconds.
        inlier_tol_sec: Nominal strict residual tolerance in seconds.

    Returns:
        Tuple ``(ibi, anchor_t)`` if a drift-free constant-BPM lattice passes all
        coverage and stability guards, else ``None``.
    """
    if bt.size < 12:
        return None
    ibis = np.diff(bt)
    seed_info = _outlier_trimmed_seed_ibis(ibis)
    if seed_info is None:
        return None
    med_trim, seeds = seed_info

    best_fit: tuple[float, float, float, float] | None = None
    for seed_ibi in seeds:
        for q in (0.20, 0.35, 0.50, 0.65, 0.80):
            idx_a = int(q * (bt.size - 1))
            anchor_t = float(bt[idx_a])
            left_gap = anchor_t - float(bt[idx_a - 1]) if idx_a > 0 else seed_ibi
            right_gap = (
                float(bt[idx_a + 1]) - anchor_t if idx_a + 1 < bt.size else seed_ibi
            )
            if min(left_gap, right_gap) > 1.5 * seed_ibi:
                continue

            cur_ibi = float(seed_ibi)
            ok = True
            for span_sec in (3.0, 9.0, 24.0, 60.0, 1e9, 1e9):
                local = bt[np.abs(bt - anchor_t) <= span_sec]
                if local.size < 4:
                    local = bt
                k = np.rint((local - anchor_t) / cur_ibi)
                resid = local - (anchor_t + k * cur_ibi)
                tol = (
                    0.30 * cur_ibi
                    if span_sec < 1e8
                    else min(max(0.075, 2.2 * float(inlier_tol_sec)), 0.28 * cur_ibi)
                )
                mask = np.abs(resid) <= tol
                if int(np.sum(mask)) < 4 or np.unique(k[mask]).size < 2:
                    if span_sec < 1e8:
                        continue
                    ok = False
                    break
                slope, intercept = np.polyfit(k[mask], local[mask], 1)
                if not (slope > 1e-4 and np.isfinite(slope) and np.isfinite(intercept)):
                    ok = False
                    break
                cur_ibi = float(slope)
                anchor_t = float(intercept)
            if not ok:
                continue

            # Prevent hallucinating a phantom 2x sub-lattice on noisy single-octave beats.
            if (
                cur_ibi < 0.75 * med_trim
                and float(np.mean(ibis <= 1.35 * cur_ibi)) < 0.10
            ):
                continue

            loose_tol = min(max(0.075, 2.2 * float(inlier_tol_sec)), 0.28 * cur_ibi)
            k_all = np.rint((bt - anchor_t) / cur_ibi)
            signed_all = bt - (anchor_t + k_all * cur_ibi)
            abs_all = np.abs(signed_all)
            inlier_mask = abs_all <= loose_tol
            loose_frac = float(np.mean(inlier_mask))
            mid = bt.size // 2
            left_frac = float(np.mean(inlier_mask[:mid]))
            right_frac = float(np.mean(inlier_mask[mid:]))
            both_halves_ok = (
                loose_frac >= 0.80 and left_frac >= 0.70 and right_frac >= 0.70
            )
            dominant_half_ok = loose_frac >= 0.65 and max(left_frac, right_frac) >= 0.90
            if not (both_halves_ok or dominant_half_ok):
                continue

            med_err = float(np.median(abs_all[inlier_mask]))
            if med_err > min(0.045, 0.14 * cur_ibi):
                continue
            if not _has_zero_rubato_drift(signed_all[inlier_mask], cur_ibi):
                continue

            if (
                best_fit is None
                or loose_frac > best_fit[0] + 0.02
                or (
                    abs(loose_frac - best_fit[0]) <= 0.02
                    and med_err < best_fit[1] - 0.0005
                )
            ):
                best_fit = (loose_frac, med_err, cur_ibi, anchor_t)

    if best_fit is None:
        return None
    return best_fit[2], best_fit[3]


def stitch_piecewise_section_seam(
    prev_bt: np.ndarray,
    cur_bt: np.ndarray,
    *,
    tol_sec: float = 0.035,
    snap_tol_sec: float = 0.015,
) -> tuple[np.ndarray, np.ndarray]:
    """Stitch an anomalous gap between two adjacent constant-BPM lattice sections.

    When Beat This! drops beats across a sharp tempo jump (e.g., ``150 -> 205``
    BPM), concatenating the two independently regularized lattices leaves a
    wide gap (e.g. ``0.77s``) that StepMania exports as a spurious 1-beat
    slowdown (``77.5 BPM``). When extrapolating ``prev_bt`` and ``cur_bt``
    intersects within ``tol_sec``, this trims overhang beats from ``prev_bt``
    and fills the missing beats of ``cur_bt`` cleanly.

    Args:
        prev_bt: Beat timestamps of the preceding section.
        cur_bt: Beat timestamps of the following section.
        tol_sec: Maximum intersection error (seconds) to stitch the seam.
        snap_tol_sec: When intersection error is within ``snap_tol_sec``,
            anchor ``cur_bt`` directly onto the join beat so ``#BPMS`` emits an
            exact two-tempo transition with zero bridge BPM segment.

    Returns:
        Tuple ``(stitched_prev_bt, stitched_cur_bt)``.
    """
    prev = np.asarray(prev_bt, dtype=np.float64).reshape(-1)
    cur = np.asarray(cur_bt, dtype=np.float64).reshape(-1)
    if prev.size < 4 or cur.size < 4:
        return prev, cur

    prev_ibis = np.diff(prev)
    cur_ibis = np.diff(cur)
    ibi_prev = float(np.median(prev_ibis))
    ibi_cur = float(np.median(cur_ibis))
    if ibi_prev <= 1e-4 or ibi_cur <= 1e-4:
        return prev, cur
    if (
        float(np.max(np.abs(prev_ibis - ibi_prev))) > 0.015
        or float(np.max(np.abs(cur_ibis - ibi_cur))) > 0.015
    ):
        return prev, cur

    gap = float(cur[0] - prev[-1])
    if 0.85 * min(ibi_prev, ibi_cur) <= gap <= 1.15 * max(ibi_prev, ibi_cur):
        return prev, cur

    best: tuple[float, int, int, float] | None = None
    max_trim = min(4, int(prev.size) - 4)
    for delta_prev in range(-max_trim, 9):
        t_join_prev = float(prev[-1]) + float(delta_prev) * ibi_prev
        if t_join_prev >= float(cur[0]) - 0.5 * ibi_cur:
            continue
        k_est = int(round((float(cur[0]) - t_join_prev) / ibi_cur))
        for k_cur in (k_est - 1, k_est, k_est + 1):
            if k_cur < 1 or k_cur > 12:
                continue
            t_join_cur = float(cur[0]) - float(k_cur) * ibi_cur
            err = abs(t_join_prev - t_join_cur)
            if err > float(tol_sec):
                continue
            score = err + 0.002 * abs(delta_prev) + 0.0005 * k_cur
            if best is None or score < best[0]:
                best = (score, delta_prev, k_cur, err)

    if best is None:
        return prev, cur

    _, delta_prev, k_cur, err = best
    if delta_prev < 0:
        new_prev = prev[: prev.size + delta_prev]
    elif delta_prev > 0:
        ext = (
            float(prev[-1]) + np.arange(1, delta_prev + 1, dtype=np.float64) * ibi_prev
        )
        new_prev = np.concatenate([prev, ext])
    else:
        new_prev = prev

    t_join = float(new_prev[-1])
    if err <= float(snap_tol_sec):
        new_cur = t_join + np.arange(1, k_cur + cur.size, dtype=np.float64) * ibi_cur
    elif k_cur > 1:
        fill = np.linspace(t_join, float(cur[0]), num=k_cur + 1, dtype=np.float64)[1:-1]
        new_cur = np.concatenate([fill, cur])
    else:
        new_cur = cur
    return new_prev, new_cur
