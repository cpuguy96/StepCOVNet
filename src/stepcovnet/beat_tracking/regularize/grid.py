"""Beat-grid tempo regularization and top-level beat estimation entrypoint."""

from __future__ import annotations

import pathlib
import warnings

import librosa
import numpy as np
import torch

from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.beat_tracking import lattice, lattice_intro
from stepcovnet.beat_tracking.beat_this import model as beat_this_model
from stepcovnet.beat_tracking.regularize import backends, drift, lattice_fit
from stepcovnet.core import audio_io

SUSTAINED_DRIFT_TOL_SEC = drift.SUSTAINED_DRIFT_TOL_SEC
SUSTAINED_DRIFT_MIN_BEATS = drift.SUSTAINED_DRIFT_MIN_BEATS
has_sustained_local_drift = drift.has_sustained_local_drift

__all__ = [
    "SUSTAINED_DRIFT_MIN_BEATS",
    "SUSTAINED_DRIFT_TOL_SEC",
    "estimate_beats",
    "has_sustained_local_drift",
    "regularize_beat_grid",
]


def regularize_beat_grid(
    beat_grid: beat_grid_mod.BeatGrid,
    *,
    audio_duration_sec: float | None = None,
    inlier_tol_sec: float = 0.035,
    min_inlier_fraction: float = 0.85,
    integer_bpm_tol: float = 0.03,
    piecewise_sections: bool = True,
    octave_aware: bool = True,
) -> beat_grid_mod.BeatGrid:
    """Fit a drift-free constant-BPM lattice (globally or per tempo section).

    Neural beat trackers occasionally drop a beat during silent breakdowns,
    emit spurious extra beats during fills, or flicker between tempo octaves
    (``0.5× / 1× / 2×``). For steady-tempo songs, fitting an integer-indexed
    lattice ``t(k) = t0 + k * ibi`` recovers tempo to ~0.01 BPM, bridges
    dropped beats, removes spurious beats, and aligns downbeats onto exact
    4-beat bar lines. When a single 1× fit fails because the tracker flickered
    between power-of-2 octaves (when ``octave_aware`` is True), an octave-aware
    global lattice unifies the song onto one musical constant-BPM grid. For
    genuine medleys and variable-tempo songs (when ``piecewise_sections`` is
    True), each contiguous constant-tempo section is regularized independently
    (including per-section octave-flicker unification, corroborated local
    ritardando preservation, and ``> 250 BPM`` double-time folding) while
    leaving unstructured rubato sections untouched.

    Args:
        beat_grid: Input :class:`BeatGrid`.
        audio_duration_sec: Optional full audio duration to extend the lattice
            through quiet intros/outros.
        inlier_tol_sec: Maximum residual (seconds) for a beat to count as an
            inlier on the constant-BPM lattice.
        min_inlier_fraction: Minimum fraction of beats that must be inliers to
            replace the raw grid with the regularized constant-BPM lattice.
        integer_bpm_tol: Maximum distance (BPM) from an integer tempo to test
            an exact integer-BPM lock (``0.0`` disables integer locking).
        piecewise_sections: When True (default), fall back to per-section
            constant-BPM regularization on variable-tempo songs and medleys.
        octave_aware: When True (default), unify power-of-2 octave flickers
            (``0.5× / 1× / 2×``) onto a single musical BPM grid and fold
            ``> 250 BPM`` double-time sections.

    Returns:
        Regularized :class:`BeatGrid` (global or piecewise-constant), or the
        original ``beat_grid`` if no section fits a clean tempo lattice.
    """
    return _regularize_beat_grid_impl(
        beat_grid,
        audio_duration_sec=audio_duration_sec,
        inlier_tol_sec=inlier_tol_sec,
        min_inlier_fraction=min_inlier_fraction,
        integer_bpm_tol=integer_bpm_tol,
        piecewise_sections=piecewise_sections,
        octave_aware=octave_aware,
        allow_drift_split=piecewise_sections,
    )


def _regularize_beat_grid_impl(
    beat_grid: beat_grid_mod.BeatGrid,
    *,
    audio_duration_sec: float | None = None,
    inlier_tol_sec: float = 0.035,
    min_inlier_fraction: float = 0.85,
    integer_bpm_tol: float = 0.03,
    piecewise_sections: bool = True,
    octave_aware: bool = True,
    allow_drift_split: bool = True,
) -> beat_grid_mod.BeatGrid:
    """Implement :func:`regularize_beat_grid` with explicit drift-split control.

    Args:
        beat_grid: Input :class:`BeatGrid`.
        audio_duration_sec: Optional audio duration for lattice extension.
        inlier_tol_sec: Maximum beat residual (seconds) for an inlier.
        min_inlier_fraction: Minimum inlier fraction required for lattice lock.
        integer_bpm_tol: Maximum distance (BPM) for integer-BPM locking.
        piecewise_sections: Whether multi-tempo section splitting is enabled.
        octave_aware: Whether power-of-2 octave unification is enabled.
        allow_drift_split: Whether corroborated local tempo-drift splitting is
            enabled for this call.

    Returns:
        Regularized :class:`BeatGrid`, or ``beat_grid`` unchanged.
    """
    bt = np.asarray(beat_grid.beat_times, dtype=np.float64).reshape(-1)
    if bt.size < 8:
        return beat_grid

    ibis = np.diff(bt)
    med_ibi = float(np.median(ibis))
    if med_ibi <= 1e-4:
        return beat_grid
    inlier_ibis = ibis[np.abs(ibis - med_ibi) <= 0.15 * med_ibi]
    ibi = float(np.mean(inlier_ibis)) if inlier_ibis.size > 0 else med_ibi
    anchor_t = float(bt[bt.size // 2])

    global_fit_ok = True
    # Progressive outward span expansion prevents localized spur bursts from
    # biasing the initial slope or phase-wrapping at track boundaries.
    for span_sec in (2.5, 8.0, 24.0, 72.0, 1e9, 1e9):
        local = bt[np.abs(bt - anchor_t) <= span_sec]
        if local.size < 4:
            local = bt
        k = np.rint((local - anchor_t) / ibi)
        resid = local - (anchor_t + k * ibi)
        tol = (
            max(float(inlier_tol_sec), 0.12 * ibi)
            if span_sec < 1e8
            else min(float(inlier_tol_sec), 0.26 * ibi)
        )
        mask = np.abs(resid) <= tol
        if int(np.sum(mask)) < 4 or np.unique(k[mask]).size < 2:
            if span_sec < 1e8:
                continue
            global_fit_ok = False
            break
        slope, intercept = np.polyfit(k[mask], local[mask], 1)
        if not (slope > 1e-4 and np.isfinite(slope) and np.isfinite(intercept)):
            global_fit_ok = False
            break
        ibi = float(slope)
        anchor_t = float(intercept)

    k_all = np.rint((bt - anchor_t) / ibi)
    signed_resid_all = bt - (anchor_t + k_all * ibi)
    resid_all = np.abs(signed_resid_all)
    inlier_mask = resid_all <= float(inlier_tol_sec)
    inlier_fraction = float(np.mean(inlier_mask))
    k_span = (
        int(np.floor((bt[-1] - anchor_t) / ibi))
        - int(np.ceil((bt[0] - anchor_t) / ibi))
        + 1
    )
    lattice_coverage = float(np.unique(k_all[inlier_mask]).size) / float(max(1, k_span))
    has_short_ibis = float(np.mean(ibis <= 0.60 * ibi)) >= 0.08
    has_octave_jumps = octave_aware and has_short_ibis
    eff_drift_tol = max(float(inlier_tol_sec), SUSTAINED_DRIFT_TOL_SEC)
    raw_global_ok = global_fit_ok and (
        inlier_fraction >= float(min_inlier_fraction)
        or (
            lattice_coverage >= float(min_inlier_fraction)
            and inlier_fraction >= float(min_inlier_fraction) - 0.08
        )
    )
    if raw_global_ok and not has_octave_jumps:
        drift_spans = drift.find_corroborated_tempo_drift_spans(
            bt, ibi, anchor_t, drift_tol_sec=eff_drift_tol
        )
        if drift_spans:
            if not allow_drift_split:
                return beat_grid
            return drift.regularize_around_drift_spans(
                beat_grid,
                drift_spans,
                regularize_fn=regularize_beat_grid,
                audio_duration_sec=audio_duration_sec,
                inlier_tol_sec=inlier_tol_sec,
                min_inlier_fraction=min_inlier_fraction,
                integer_bpm_tol=integer_bpm_tol,
            )
    global_accepted = raw_global_ok
    octave_global_used = False
    trimmed_global_used = False

    if not global_accepted:
        db_all = np.asarray(beat_grid.downbeat_times, dtype=np.float64).reshape(-1)
        oct_fit = (
            lattice_fit.fit_octave_aware_global_lattice(
                bt,
                db_all,
                inlier_tol_sec=inlier_tol_sec,
                min_inlier_fraction=min_inlier_fraction,
            )
            if octave_aware
            else None
        )
        if oct_fit is not None:
            ibi, anchor_t = oct_fit
            k_all = np.rint((bt - anchor_t) / ibi)
            resid_all = np.abs(bt - (anchor_t + k_all * ibi))
            inlier_mask = resid_all <= float(inlier_tol_sec)
            octave_global_used = True
        else:
            min_sec = min(24, max(12, int(bt.size) // 16))
            sections = lattice.segment_beats_by_tempo(
                bt,
                rel_tol=0.07 if octave_aware else 0.06,
                min_section_beats=min_sec,
                octave_folded=octave_aware,
            )
            if len(sections) <= 1 or not lattice_fit.has_multiple_steady_tempos(
                bt, sections, octave_aware=octave_aware
            ):
                trimmed_fit = lattice_fit.fit_outlier_trimmed_global_lattice(
                    bt, inlier_tol_sec=inlier_tol_sec
                )
                if trimmed_fit is not None:
                    t_ibi, t_anc = trimmed_fit
                    trim_drift_spans = (
                        drift.find_corroborated_tempo_drift_spans(
                            bt, t_ibi, t_anc, drift_tol_sec=eff_drift_tol
                        )
                        if not has_octave_jumps
                        else []
                    )
                    if trim_drift_spans:
                        if not allow_drift_split:
                            return beat_grid
                        return drift.regularize_around_drift_spans(
                            beat_grid,
                            trim_drift_spans,
                            regularize_fn=regularize_beat_grid,
                            audio_duration_sec=audio_duration_sec,
                            inlier_tol_sec=inlier_tol_sec,
                            min_inlier_fraction=min_inlier_fraction,
                            integer_bpm_tol=integer_bpm_tol,
                        )
                    ibi, anchor_t = t_ibi, t_anc
                    loose_tol = min(max(0.075, 2.2 * float(inlier_tol_sec)), 0.28 * ibi)
                    k_all = np.rint((bt - anchor_t) / ibi)
                    resid_all = np.abs(bt - (anchor_t + k_all * ibi))
                    inlier_mask = resid_all <= loose_tol
                    trimmed_global_used = True
                elif len(sections) <= 1:
                    if not piecewise_sections or bt.size < 24:
                        return beat_grid
                    mid = bt.size // 2
                    half_has_clean = False
                    for s_h, e_h in ((0, mid), (mid, bt.size)):
                        half_grid = beat_grid_mod.BeatGrid(
                            beat_times=bt[s_h:e_h],
                            downbeat_times=np.zeros(0, dtype=np.float64),
                            bpm=beat_grid_mod.robust_bpm_from_beats(bt[s_h:e_h]),
                            tracker=beat_grid.tracker,
                        )
                        half_reg = regularize_beat_grid(
                            half_grid,
                            inlier_tol_sec=inlier_tol_sec,
                            min_inlier_fraction=0.90,
                            integer_bpm_tol=integer_bpm_tol,
                            piecewise_sections=False,
                            octave_aware=False,
                        )
                        if half_reg is not half_grid:
                            half_has_clean = True
                            break
                    if not half_has_clean:
                        return beat_grid
                    sections = [(0, mid), (mid, bt.size)]
            if not trimmed_global_used and not piecewise_sections:
                return beat_grid
            if not trimmed_global_used:
                merged_beats_parts: list[np.ndarray] = []
                merged_db_parts: list[np.ndarray] = []
                any_section_regularized = False
                prev_unregularized_chaotic = False
                sec_min_inlier = min(0.75, float(min_inlier_fraction))
                for s, e_idx in sections:
                    sec_was_regularized = False
                    sec_used_oct_fit = False
                    sec_bt = bt[s:e_idx]
                    sec_db = (
                        db_all[
                            (db_all >= sec_bt[0] - 0.05) & (db_all <= sec_bt[-1] + 0.05)
                        ]
                        if db_all.size > 0
                        else np.zeros(0, dtype=np.float64)
                    )
                    if sec_bt.size >= 8:
                        sec_grid = beat_grid_mod.BeatGrid(
                            beat_times=sec_bt,
                            downbeat_times=sec_db,
                            bpm=beat_grid_mod.robust_bpm_from_beats(sec_bt),
                            tracker=beat_grid.tracker,
                        )
                        sec_reg = _regularize_beat_grid_impl(
                            sec_grid,
                            inlier_tol_sec=inlier_tol_sec,
                            min_inlier_fraction=sec_min_inlier,
                            integer_bpm_tol=integer_bpm_tol,
                            piecewise_sections=False,
                            octave_aware=False,
                            allow_drift_split=True,
                        )
                        sec_oct_fit: tuple[float, float] | None = None
                        if octave_aware and sec_reg is sec_grid:
                            sec_oct_fit = lattice_fit.fit_octave_aware_global_lattice(
                                sec_bt,
                                sec_db,
                                inlier_tol_sec=inlier_tol_sec,
                                min_inlier_fraction=sec_min_inlier,
                                min_harmonic_fraction=0.65,
                            )
                        if sec_oct_fit is not None:
                            s_ibi, s_anc = sec_oct_fit
                            s_bpm = 60.0 / max(s_ibi, 1e-6)
                            if (
                                integer_bpm_tol > 0.0
                                and round(s_bpm) >= 40
                                and abs(s_bpm - float(round(s_bpm)))
                                <= max(float(integer_bpm_tol), 0.05)
                            ):
                                ibi_i = 60.0 / float(round(s_bpm))
                                k_i = np.rint((sec_bt - s_anc) / ibi_i)
                                anc_i = float(np.median(sec_bt - k_i * ibi_i))
                                if (
                                    float(
                                        np.mean(
                                            np.abs(sec_bt - (anc_i + k_i * ibi_i))
                                            <= float(inlier_tol_sec)
                                        )
                                    )
                                    >= 0.70
                                ):
                                    s_ibi, s_anc = ibi_i, anc_i
                            k_lo = int(np.ceil((sec_bt[0] - 0.05 - s_anc) / s_ibi))
                            k_hi = int(np.floor((sec_bt[-1] + 0.05 - s_anc) / s_ibi))
                            if k_hi - k_lo >= 1:
                                ks_s = np.arange(k_lo, k_hi + 1, dtype=np.int64)
                                sb = s_anc + ks_s.astype(np.float64) * s_ibi
                                any_section_regularized = True
                                sec_was_regularized = True
                                sec_used_oct_fit = True
                                if sec_db.size > 0:
                                    db_ks = np.rint((sec_db - s_anc) / s_ibi).astype(
                                        np.int64
                                    )
                                    db_rs = np.abs(sec_db - (s_anc + db_ks * s_ibi))
                                    v_db = db_ks[db_rs <= float(inlier_tol_sec)]
                                    if v_db.size > 0:
                                        bp = int(
                                            np.argmax(
                                                np.bincount(
                                                    np.mod(v_db, 4), minlength=4
                                                )
                                            )
                                        )
                                        sd = sb[np.mod(ks_s, 4) == bp]
                                    else:
                                        sd = sb[::4]
                                else:
                                    sd = np.zeros(0, dtype=np.float64)
                            else:
                                sb, sd = sec_bt, sec_db
                        else:
                            sb = sec_reg.beat_times
                            sb = sb[
                                (sb >= sec_bt[0] - 0.05) & (sb <= sec_bt[-1] + 0.05)
                            ]
                            if sb.size >= 2:
                                if sec_reg is not sec_grid:
                                    any_section_regularized = True
                                    sec_was_regularized = True
                                if octave_aware and sec_reg.bpm > 250.0:
                                    sec_ibi = 60.0 / max(float(sec_reg.bpm), 1e-6)
                                    folded_ibi, folded_anchor = (
                                        lattice_fit.choose_musical_octave_and_phase(
                                            sec_bt,
                                            sec_db,
                                            sec_ibi,
                                            float(sb[0]),
                                            max_bpm=250.0,
                                        )
                                    )
                                    k_lo = int(
                                        np.ceil(
                                            (sec_bt[0] - 0.05 - folded_anchor)
                                            / folded_ibi
                                        )
                                    )
                                    k_hi = int(
                                        np.floor(
                                            (sec_bt[-1] + 0.05 - folded_anchor)
                                            / folded_ibi
                                        )
                                    )
                                    if k_hi - k_lo >= 1:
                                        ks_f = np.arange(k_lo, k_hi + 1, dtype=np.int64)
                                        sb = (
                                            folded_anchor
                                            + ks_f.astype(np.float64) * folded_ibi
                                        )
                                        any_section_regularized = True
                                        sec_was_regularized = True
                                        sec_used_oct_fit = True
                                        if sec_db.size > 0:
                                            db_kf = np.rint(
                                                (sec_db - folded_anchor) / folded_ibi
                                            ).astype(np.int64)
                                            db_rf = np.abs(
                                                sec_db
                                                - (folded_anchor + db_kf * folded_ibi)
                                            )
                                            v_db = db_kf[db_rf <= float(inlier_tol_sec)]
                                            if v_db.size > 0:
                                                bp = int(
                                                    np.argmax(
                                                        np.bincount(
                                                            np.mod(v_db, 4), minlength=4
                                                        )
                                                    )
                                                )
                                                sd = sb[np.mod(ks_f, 4) == bp]
                                            else:
                                                sd = sb[::4]
                                        else:
                                            sd = np.zeros(0, dtype=np.float64)
                                    else:
                                        sd = sec_reg.downbeat_times
                                else:
                                    sd = sec_reg.downbeat_times
                                sd = (
                                    sd[(sd >= sb[0] - 1e-4) & (sd <= sb[-1] + 1e-4)]
                                    if sd.size > 0
                                    else np.zeros(0, dtype=np.float64)
                                )
                            else:
                                sb, sd = sec_bt, sec_db
                    else:
                        sb, sd = sec_bt, sec_db

                    if (
                        merged_beats_parts
                        and prev_unregularized_chaotic
                        and sec_was_regularized
                        and not sec_used_oct_fit
                    ):
                        merged_beats_parts[-1], sb, sd = (
                            lattice_intro.trim_chaotic_section_lead(
                                merged_beats_parts[-1],
                                sec_bt,
                                sb,
                                sd,
                                tol_sec=float(inlier_tol_sec),
                                min_inlier_fraction=sec_min_inlier,
                            )
                        )

                    if merged_beats_parts and sb.size > 0:
                        stitched_prev, sb = lattice_fit.stitch_piecewise_section_seam(
                            merged_beats_parts[-1],
                            sb,
                            tol_sec=float(inlier_tol_sec),
                        )
                        merged_beats_parts[-1] = stitched_prev
                        if merged_db_parts and stitched_prev.size > 0:
                            max_prev_t = float(stitched_prev[-1]) + 1e-4
                            merged_db_parts[-1] = merged_db_parts[-1][
                                merged_db_parts[-1] <= max_prev_t
                            ]
                        min_t = float(merged_beats_parts[-1][-1]) + 0.05
                        sb = sb[sb >= min_t]
                        sd = sd[sd >= min_t]
                    if sb.size > 0:
                        merged_beats_parts.append(sb)
                        prev_unregularized_chaotic = (
                            not sec_was_regularized
                            and lattice_intro.is_chaotic_beat_section(sb)
                        )
                    else:
                        prev_unregularized_chaotic = False
                    if sd.size > 0:
                        merged_db_parts.append(sd)

                if not any_section_regularized or not merged_beats_parts:
                    return beat_grid
                merged_bt = beat_grid_mod.clean_beat_times(
                    np.concatenate(merged_beats_parts)
                )
                if merged_bt.size < 2:
                    return beat_grid
                merged_db = (
                    beat_grid_mod.clean_beat_times(np.concatenate(merged_db_parts))
                    if merged_db_parts
                    else np.zeros(0, dtype=np.float64)
                )
                return beat_grid_mod.BeatGrid(
                    beat_times=merged_bt,
                    downbeat_times=merged_db,
                    bpm=beat_grid_mod.robust_bpm_from_beats(merged_bt),
                    tracker=beat_grid.tracker,
                )
    elif (
        octave_aware
        and not trimmed_global_used
        and inlier_fraction < 0.95
        and has_short_ibis
    ):
        db_all = np.asarray(beat_grid.downbeat_times, dtype=np.float64).reshape(-1)
        oct_fit = lattice_fit.fit_octave_aware_global_lattice(
            bt,
            db_all,
            inlier_tol_sec=inlier_tol_sec,
            min_inlier_fraction=min_inlier_fraction,
        )
        if oct_fit is not None and oct_fit[0] < 0.75 * ibi:
            oct_ibi, oct_anchor = oct_fit
            oct_k = np.rint((bt - oct_anchor) / oct_ibi)
            oct_resid = np.abs(bt - (oct_anchor + oct_k * oct_ibi))
            oct_mask = oct_resid <= float(inlier_tol_sec)
            if float(np.mean(oct_mask)) > inlier_fraction + 0.03:
                ibi, anchor_t = oct_ibi, oct_anchor
                k_all, resid_all, inlier_mask = oct_k, oct_resid, oct_mask
                octave_global_used = True

    if octave_aware and 60.0 / max(ibi, 1e-6) > 250.0:
        db_all = np.asarray(beat_grid.downbeat_times, dtype=np.float64).reshape(-1)
        ibi, anchor_t = lattice_fit.choose_musical_octave_and_phase(
            bt, db_all, ibi, anchor_t, max_bpm=250.0
        )
        k_all = np.rint((bt - anchor_t) / ibi)
        resid_all = np.abs(bt - (anchor_t + k_all * ibi))
        inlier_mask = resid_all <= float(inlier_tol_sec)

    # Safe integer-BPM lock: eliminate ~0.01–0.02 BPM estimation drift on
    # steady studio/electronic tracks while preserving genuinely fractional BPMs.
    cont_bpm = 60.0 / max(ibi, 1e-6)
    nearest_int_bpm = round(cont_bpm)
    int_tol = (
        min(max(0.075, 2.2 * float(inlier_tol_sec)), 0.28 * ibi)
        if trimmed_global_used
        else float(inlier_tol_sec)
    )
    if (
        integer_bpm_tol > 0.0
        and nearest_int_bpm >= 40
        and abs(cont_bpm - float(nearest_int_bpm)) <= float(integer_bpm_tol)
        and int(np.sum(inlier_mask)) >= 4
    ):
        ibi_int = 60.0 / float(nearest_int_bpm)
        inlier_bt = bt[inlier_mask]
        inlier_k = k_all[inlier_mask]
        anchor_int = float(np.median(inlier_bt - inlier_k * ibi_int))
        resid_int_all = np.abs(
            bt - (anchor_int + np.rint((bt - anchor_int) / ibi_int) * ibi_int)
        )
        signed_int = inlier_bt - (anchor_int + inlier_k * ibi_int)
        q_n = max(1, signed_int.size // 4)
        int_drift = abs(
            float(np.median(signed_int[-q_n:])) - float(np.median(signed_int[:q_n]))
        )
        base_req = min(float(min_inlier_fraction), float(np.mean(inlier_mask)))
        req_frac = (
            base_req - 0.02 if (octave_global_used or trimmed_global_used) else base_req
        )
        if (
            float(np.mean(resid_int_all <= int_tol)) >= req_frac
            and float(np.median(np.abs(signed_int)))
            <= float(np.median(resid_all[inlier_mask])) + 0.005
            and int_drift <= 0.015
        ):
            ibi = ibi_int
            anchor_t = anchor_int

    return lattice.build_regularized_beat_grid(
        beat_grid,
        ibi,
        anchor_t,
        audio_duration_sec=audio_duration_sec,
        inlier_tol_sec=int_tol,
    )


def _estimate_beats_librosa_or_fallback(
    audio_path: str,
    *,
    fallback_bpm: float | None = None,
) -> beat_grid_mod.BeatGrid:
    """Estimate beats via librosa, falling back to a steady tempo grid on failure."""
    try:
        return backends.estimate_beats_librosa(audio_path)
    except (ValueError, librosa.util.exceptions.ParameterError) as exc:
        warnings.warn(
            f"Falling back to steady tempo beat grid because librosa "
            f"could not detect enough beats: {exc}",
            RuntimeWarning,
            stacklevel=3,
        )
        return backends.estimate_beats_fallback_grid(
            audio_path, fallback_bpm=fallback_bpm
        )


def estimate_beats(
    audio_path: str,
    *,
    tracker: str = beat_grid_mod.TRACKER_AUTO,
    device: str | torch.device = "auto",
    snap_to_onsets: bool = False,
    regularize_tempo: bool = True,
    fallback_bpm: float | None = None,
) -> beat_grid_mod.BeatGrid:
    """Estimate a :class:`BeatGrid` from raw audio using the selected backend.

    In ``"auto"`` mode, uses the built-in ``beat_this`` model and falls back
    gracefully to ``librosa`` (and finally a steady tempo grid) with a warning
    if the Beat This! checkpoint cannot be loaded or detects fewer than 2 beats.

    Args:
        audio_path: Path to the input audio file.
        tracker: Backend selector: ``"auto"`` (uses the built-in ``beat_this``
            tracker with automatic ``librosa`` and steady-tempo fallbacks),
            ``"beat_this"``, or ``"librosa"``.
        device: Compute device forwarded to ``beat_this``.
        snap_to_onsets: If True, apply :func:`snap_beats_to_onsets` to correct
            constant beat-annotation phase bias.
        regularize_tempo: If True (default), apply :func:`regularize_beat_grid`
            to recover exact constant BPM and bridge dropped beats on steady
            songs while leaving variable-tempo songs untouched.
        fallback_bpm: Optional manual BPM hint used only if both neural and
            librosa trackers fail in ``"auto"`` mode.

    Returns:
        Estimated :class:`BeatGrid`.

    Raises:
        ValueError: If ``tracker`` is not one of :data:`VALID_TRACKERS`.
    """
    if tracker not in beat_grid_mod.VALID_TRACKERS:
        raise ValueError(
            f"beat tracker must be one of {beat_grid_mod.VALID_TRACKERS}, got {tracker!r}"
        )
    if tracker == beat_grid_mod.TRACKER_BEAT_THIS:
        grid = backends.estimate_beats_beat_this(audio_path, device=device)
    elif tracker == beat_grid_mod.TRACKER_LIBROSA:
        grid = backends.estimate_beats_librosa(audio_path)
    elif beat_grid_mod.resolve_facade_hook(
        "beat_this_available", backends.beat_this_available
    )():
        try:
            grid = backends.estimate_beats_beat_this(audio_path, device=device)
        except beat_this_model.BeatThisCheckpointError as exc:
            warnings.warn(
                f"Falling back to librosa beat tracker because Beat This! "
                f"checkpoint could not be loaded: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            grid = _estimate_beats_librosa_or_fallback(
                audio_path, fallback_bpm=fallback_bpm
            )
        except ValueError as exc:
            warnings.warn(
                f"Falling back to librosa beat tracker because Beat This! "
                f"could not track enough beats: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            grid = _estimate_beats_librosa_or_fallback(
                audio_path, fallback_bpm=fallback_bpm
            )
    else:
        grid = _estimate_beats_librosa_or_fallback(
            audio_path, fallback_bpm=fallback_bpm
        )

    if regularize_tempo and grid.tracker != beat_grid_mod.TRACKER_FALLBACK:
        duration_sec: float | None = None
        if pathlib.Path(audio_path).is_file():
            if getattr(librosa.get_duration, "__module__", "") == "librosa.core.audio":
                duration_sec = audio_io.probe_audio_duration(audio_path)
            else:
                try:
                    duration_sec = float(librosa.get_duration(path=audio_path))
                except Exception:  # noqa: BLE001
                    duration_sec = audio_io.probe_audio_duration(audio_path)
        grid = regularize_beat_grid(grid, audio_duration_sec=duration_sec)

    if snap_to_onsets and grid.tracker != beat_grid_mod.TRACKER_FALLBACK:
        grid = beat_grid_mod.resolve_facade_hook(
            "snap_beats_to_onsets", lattice.snap_beats_to_onsets
        )(grid, audio_path)
    return grid
