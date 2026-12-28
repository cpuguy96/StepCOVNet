"""Comb-based tempo refinement, halftone doubling facade, and beat-to-onset snapping."""

from __future__ import annotations

import numpy as np

from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.beat_tracking import (
    lattice_core,
    lattice_halftime,
    lattice_intro,
    onset_envelope,
)
from stepcovnet.core import constants

fold_ibi_to_bpm_range = lattice_core.fold_ibi_to_bpm_range
octave_folded_ibi_dist = lattice_core.octave_folded_ibi_dist
segment_beats_by_tempo = lattice_core.segment_beats_by_tempo
optimal_attack_shift_sec = lattice_core.optimal_attack_shift_sec
onset_comb_profile = lattice_core.onset_comb_profile
onset_comb_score = lattice_core.onset_comb_score
build_regularized_beat_grid = lattice_core.build_regularized_beat_grid
maybe_double_halftime_from_onset_envelope = (
    lattice_halftime.maybe_double_halftime_from_onset_envelope
)
maybe_halve_doubletime_from_onset_envelope = (
    lattice_halftime.maybe_halve_doubletime_from_onset_envelope
)
repair_chaotic_leading_intro = lattice_intro.repair_chaotic_leading_intro

# Legacy private aliases preserved outside __all__ for existing callers/tests.
_quarter_comb_stats = lattice_core.quarter_comb_stats
_two_beat_highband_symmetry = lattice_halftime.two_beat_highband_symmetry
_should_double_halftime_window = lattice_halftime.should_double_halftime_window
_should_double_halftime_track = lattice_halftime.should_double_halftime_track
_align_section_downbeats = lattice_halftime.align_section_downbeats

BEAT_ZERO_CLAMP_TOL_SEC: float = 0.005
BEATS_PER_MEASURE: int = 4
MIN_SHIFT_EPS_SEC: float = 1e-6
ZERO_SNAP_EPS_SEC: float = 1e-12


def _near_zero_beat_lift_sec(times: np.ndarray) -> float:
    """Return uniform non-negative lift shifting a near-zero beat to ``0.0``.

    If the earliest beat in ``[-BEAT_ZERO_CLAMP_TOL_SEC, 0.0)`` exists, return
    ``-t`` so callers can shift ALL beats and downbeats uniformly without
    distorting ``ibi[0]`` or drifting ``BeatGrid.sm_bpm_segments()``.

    Args:
        times: 1-D array of shifted beat timestamps in seconds.

    Returns:
        Uniform lift in ``[0.0, BEAT_ZERO_CLAMP_TOL_SEC]`` seconds.
    """
    near_zero = times[(times < 0.0) & (times >= -BEAT_ZERO_CLAMP_TOL_SEC)]
    if near_zero.size == 0:
        return 0.0
    return -float(near_zero[0])


def _apply_uniform_lift(times: np.ndarray, lift_sec: float) -> np.ndarray:
    """Shift timestamps uniformly by ``lift_sec`` and snap ``-eps`` roundoff to ``0.0``.

    Args:
        times: 1-D array of timestamps in seconds.
        lift_sec: Non-negative uniform shift in seconds.

    Returns:
        Uniformly shifted timestamp array with sub-picosecond negative roundoff
        snapped to exact ``0.0``.
    """
    out = times + lift_sec if lift_sec > 0.0 else times
    return np.where((out < 0.0) & (out >= -ZERO_SNAP_EPS_SEC), 0.0, out)


def _preserve_beat_zero_parity_downbeats(
    orig_beats: np.ndarray,
    orig_downbeats: np.ndarray,
    raw_beats: np.ndarray,
    kept_beats: np.ndarray,
    kept_db: np.ndarray,
) -> np.ndarray:
    """Preserve Beat-0 odd/even parity and mod-4 bar phase when leading beats drop.

    When shifting a :class:`BeatGrid` pushes one or more leading beats below
    ``-BEAT_ZERO_CLAMP_TOL_SEC`` so they are omitted, ``kept_beats[0]`` advances
    from original index ``0`` to ``n_dropped``. Non-empty ``kept_db`` already
    sits on the original bar phase. Otherwise, when dropping leading beats
    shifts the implied bar phase (or odd/even beat parity on sparse half-note
    charts), synthesize downbeats on ``kept_beats`` aligned to the original
    anchor's mod-4 phase (falling back to mod-2 parity on 2-3 beat grids).

    Args:
        orig_beats: Original beat timestamps before shifting.
        orig_downbeats: Original downbeat timestamps before shifting.
        raw_beats: Shifted beat timestamps after near-zero clamping.
        kept_beats: Non-negative beat timestamps retained after dropping.
        kept_db: Non-negative downbeat timestamps retained after dropping.

    Returns:
        Downbeat timestamps array preserving the original bar phase and parity.
    """
    if kept_db.size > 0:
        return kept_db
    n_dropped = int(np.sum(raw_beats < 0.0))
    if n_dropped <= 0:
        return kept_db
    if orig_downbeats.size > 0 and orig_beats.size > 0:
        orig_anchor_idx = int(np.argmin(np.abs(orig_beats - float(orig_downbeats[0]))))
    else:
        orig_anchor_idx = 0
    bar_offset = (orig_anchor_idx - n_dropped) % BEATS_PER_MEASURE
    if bar_offset == 0:
        return kept_db
    if bar_offset < kept_beats.size:
        return kept_beats[bar_offset::BEATS_PER_MEASURE]
    parity_offset = (orig_anchor_idx - n_dropped) % 2
    if parity_offset != 0 and parity_offset < kept_beats.size:
        return kept_beats[parity_offset::2]
    return kept_db


def _recover_shattered_constant_bpm(
    beat_grid: beat_grid_mod.BeatGrid,
    bt: np.ndarray,
    cur_bpm: float,
    onset_env: np.ndarray,
    env_times: np.ndarray,
    dt: float,
    dur: float,
) -> beat_grid_mod.BeatGrid:
    """Recover a constant-BPM lattice when raw tracker beats span multiple octaves.

    Args:
        beat_grid: Input :class:`BeatGrid`.
        bt: 1-D array of input beat timestamps in seconds.
        cur_bpm: Current median tracker tempo in BPM.
        onset_env: 1-D attack-onset envelope array.
        env_times: 1-D timestamp grid corresponding to ``onset_env``.
        dt: Frame spacing of ``env_times`` in seconds.
        dur: Total duration of ``env_times`` in seconds.

    Returns:
        Recovered constant-BPM :class:`BeatGrid`, or ``beat_grid`` unchanged.
    """
    ibis = np.diff(bt)
    if ibis.size < 16:
        return beat_grid
    med_ibi = float(np.median(ibis))
    if med_ibi <= 1e-6:
        return beat_grid
    jagged_frac = float(np.mean(np.abs(ibis - med_ibi) / med_ibi > 0.10))
    if jagged_frac < 0.30:
        return beat_grid

    cur_ratio, _, cur_q_ok, _ = lattice_core.onset_comb_score(
        onset_env, env_times, dt, cur_bpm, dur, check_quarters=True
    )
    if cur_ratio >= 1.50 or cur_q_ok > 2:
        return beat_grid

    best: tuple[int, float, float, float] | None = None
    for mult in (1.0, 2.0):
        cb = cur_bpm * mult
        if not (60.0 <= cb <= 260.0):
            continue
        lo = max(60.0, cb * 0.97)
        hi = min(260.0, cb * 1.03)
        b_coarse, r_coarse = cb, 0.0
        for b in np.arange(lo, hi + 1e-6, 0.1):
            r, _, _, _ = lattice_core.onset_comb_score(
                onset_env, env_times, dt, float(b), dur, check_quarters=False
            )
            if r > r_coarse:
                r_coarse, b_coarse = r, float(b)

        b_fine, r_fine = b_coarse, r_coarse
        for b in np.arange(
            max(60.0, b_coarse - 0.1), min(260.0, b_coarse + 0.1) + 1e-6, 0.005
        ):
            r, _, _, _ = lattice_core.onset_comb_score(
                onset_env, env_times, dt, float(b), dur, check_quarters=False
            )
            if r > r_fine:
                r_fine, b_fine = r, float(b)

        int_b = float(round(b_fine))
        if 60.0 <= int_b <= 260.0 and abs(b_fine - int_b) <= 0.04:
            r_int, _, _, _ = lattice_core.onset_comb_score(
                onset_env, env_times, dt, int_b, dur, check_quarters=False
            )
            if r_int >= 0.97 * r_fine:
                b_fine = int_b

        ratio, anchor, q_ok, min_q = lattice_core.onset_comb_score(
            onset_env, env_times, dt, b_fine, dur, check_quarters=True
        )
        if q_ok == 4 and min_q >= 1.35 and ratio >= 1.60 and ratio >= 1.30 * cur_ratio:
            cand = (q_ok, ratio, b_fine, anchor)
            if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                best = cand

    if best is None:
        return beat_grid
    _, _, best_bpm, best_anchor = best
    return lattice_core.build_regularized_beat_grid(
        beat_grid,
        60.0 / best_bpm,
        best_anchor,
        audio_duration_sec=dur,
    )


def _maybe_snap_constant_grid_integer_bpm(
    beat_grid: beat_grid_mod.BeatGrid,
    bt: np.ndarray,
    cur_bpm: float,
    cur_ratio: float,
    onset_env: np.ndarray,
    env_times: np.ndarray,
    dt: float,
    dur: float,
) -> beat_grid_mod.BeatGrid | None:
    """Snap a slightly drifted constant-BPM lattice onto its acoustic integer BPM.

    Only applies to already-constant-BPM grids whose tracker tempo sits
    ``0.015..0.04 BPM`` away from an integer tempo, when a local ``±0.08 BPM``
    onset-comb scan peaks within ``±0.015 BPM`` of that integer with decisive
    contrast gain (``>= max(2.40, 1.10 * cur_ratio)``), at least 3 aligned
    active quarters, and beat-phase agreement with the existing tracker beats.
    Already-integer grids, mid-song stop/warp bridges (``> 0.04 BPM``), and
    genuine fractional tempos are left untouched.

    Args:
        beat_grid: Input constant-BPM :class:`BeatGrid`.
        bt: 1-D array of input beat timestamps in seconds.
        cur_bpm: Current tracker BPM of ``beat_grid``.
        cur_ratio: Onset-comb peak-to-mean contrast at ``cur_bpm``.
        onset_env: 1-D attack-onset envelope array.
        env_times: 1-D timestamp grid corresponding to ``onset_env``.
        dt: Frame spacing of ``env_times`` in seconds.
        dur: Total duration of ``env_times`` in seconds.

    Returns:
        Integer-BPM :class:`BeatGrid` when confirmed, or ``None`` otherwise.
    """
    ibis = np.diff(bt)
    if ibis.size < 8 or float(np.max(ibis) - np.min(ibis)) > 0.005:
        return None
    int_bpm = float(round(cur_bpm))
    if not (0.015 - 1e-6 <= abs(cur_bpm - int_bpm) <= 0.04 + 1e-6):
        return None

    # Scan slightly beyond [60, 250] so boundary clamping cannot fabricate a peak
    # at 60.0 or 250.0 when the true fractional tempo lies just outside.
    local_best_ratio, local_best_bpm = cur_ratio, cur_bpm
    non_int_best_ratio = cur_ratio
    for k in range(-16, 17):
        b = cur_bpm + k * 0.005
        r, _, _, _ = lattice_core.onset_comb_score(
            onset_env, env_times, dt, b, dur, check_quarters=False
        )
        if r > local_best_ratio:
            local_best_ratio, local_best_bpm = r, b
        if abs(b - int_bpm) > 1e-4 and r > non_int_best_ratio:
            non_int_best_ratio = r

    if abs(local_best_bpm - int_bpm) > 0.015 + 1e-6:
        return None

    int_ratio, int_anchor, _, _ = lattice_core.onset_comb_score(
        onset_env, env_times, dt, int_bpm, dur, check_quarters=False
    )
    if int_ratio < max(2.40, cur_ratio * 1.10) or int_ratio < 0.97 * non_int_best_ratio:
        return None

    acc_int, ibi_int = lattice_core.onset_comb_profile(
        onset_env, env_times, dt, int_bpm
    )
    n_active_q, active_q_ok, _ = lattice_core.quarter_comb_stats(
        onset_env,
        env_times,
        ibi_int,
        acc_int.size,
        int(np.argmax(acc_int)),
        int_anchor,
        dur,
        skip_silent=True,
        min_q_ratio=1.50,
    )
    if n_active_q < 3:
        return None
    if active_q_ok < 3:
        # Allow one quieter breakdown quarter (ratio >= 1.35 instead of 1.50)
        # only when the integer tempo sits tightly at the local comb peak
        # (<= 0.010 BPM) and delivers a decisive contrast gain (>= max(3.0, 1.35x)).
        if not (
            abs(local_best_bpm - int_bpm) <= 0.010 + 1e-6
            and int_ratio >= max(3.0, cur_ratio * 1.35)
        ):
            return None
        _n_act_soft, active_q_ok_soft, _ = lattice_core.quarter_comb_stats(
            onset_env,
            env_times,
            ibi_int,
            acc_int.size,
            int(np.argmax(acc_int)),
            int_anchor,
            dur,
            skip_silent=True,
            min_q_ratio=1.35,
        )
        if active_q_ok_soft < 3:
            return None

    # Keep beat phase aligned with the tracker beats (median absolute residual
    # catches ±0.5*ibi branch-cut straddling that cancels under signed median).
    phase_resid = bt - (int_anchor + np.rint((bt - int_anchor) / ibi_int) * ibi_int)
    if float(np.median(np.abs(phase_resid))) > 0.15 * ibi_int:
        return None

    return lattice_core.build_regularized_beat_grid(
        beat_grid,
        ibi_int,
        int_anchor,
        audio_duration_sec=dur,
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

    cur_ratio, _, _, _ = lattice_core.onset_comb_score(
        onset_env, env_times, dt, cur_bpm, dur, check_quarters=False
    )
    lo = max(60.0, cur_bpm * 0.975)
    hi = min(260.0, cur_bpm * 1.025)
    best_c_ratio, best_c_bpm = cur_ratio, cur_bpm
    for b in np.arange(lo, hi + 1e-6, 0.05):
        r, _, _, _ = lattice_core.onset_comb_score(
            onset_env, env_times, dt, float(b), dur, check_quarters=False
        )
        if r > best_c_ratio:
            best_c_ratio, best_c_bpm = r, float(b)

    best_f_ratio, best_f_bpm = best_c_ratio, best_c_bpm
    for b in np.arange(best_c_bpm - 0.08, best_c_bpm + 0.081, 0.005):
        r, _, _, _ = lattice_core.onset_comb_score(
            onset_env, env_times, dt, float(b), dur, check_quarters=False
        )
        if r > best_f_ratio:
            best_f_ratio, best_f_bpm = r, float(b)

    int_bpm = float(round(best_f_bpm))
    if int_bpm >= 60.0 and abs(best_f_bpm - int_bpm) <= 0.03:
        int_ratio, _, _, _ = lattice_core.onset_comb_score(
            onset_env, env_times, dt, int_bpm, dur, check_quarters=False
        )
        if int_ratio >= 0.97 * best_f_ratio:
            best_f_bpm = int_bpm

    best_ratio, best_anchor, best_q_ok, best_min_q = lattice_core.onset_comb_score(
        onset_env, env_times, dt, best_f_bpm, dur, check_quarters=True
    )
    acc_best, ibi_best = lattice_core.onset_comb_profile(
        onset_env, env_times, dt, best_f_bpm
    )
    n_active_q, active_q_ok, active_min_q = lattice_core.quarter_comb_stats(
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
        sections = lattice_core.segment_beats_by_tempo(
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
        snapped_int = _maybe_snap_constant_grid_integer_bpm(
            beat_grid, bt, cur_bpm, cur_ratio, onset_env, env_times, dt, dur
        )
        if snapped_int is not None:
            return snapped_int
        return _recover_shattered_constant_bpm(
            beat_grid, bt, cur_bpm, onset_env, env_times, dt, dur
        )

    return lattice_core.build_regularized_beat_grid(
        beat_grid,
        60.0 / best_f_bpm,
        best_anchor,
        audio_duration_sec=dur,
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
        refine_tempo: When True (default), fix sub-BPM drift, half-time octave
            errors, and chaotic unregularized leading intros via phase-coherent
            onset-envelope scoring before snapping.

    Returns:
        New :class:`BeatGrid` shifted onto audio attack transients.
    """
    if max_shift_ms <= 0.0 or step_ms <= 0.0:
        return beat_grid
    y, sr = beat_grid_mod.load_mono_audio_cached(audio_path, sr=constants.TARGET_SR)
    onset_env, env_times = beat_grid_mod.resolve_facade_hook(
        "compute_attack_onset_envelope", onset_envelope.compute_attack_onset_envelope
    )(y, int(sr))
    if onset_env.size == 0 or float(np.max(onset_env)) <= 0.0:
        return beat_grid

    if refine_tempo:
        beat_grid = refine_constant_bpm_from_onset_envelope(
            beat_grid, onset_env, env_times
        )
        doubled_grid = lattice_halftime.maybe_double_halftime_from_onset_envelope(
            beat_grid, onset_env, env_times, y=y, sr=int(sr)
        )
        if doubled_grid is not beat_grid:
            beat_grid = refine_constant_bpm_from_onset_envelope(
                doubled_grid, onset_env, env_times
            )
        else:
            halved_grid = lattice_halftime.maybe_halve_doubletime_from_onset_envelope(
                beat_grid, onset_env, env_times, y=y, sr=int(sr)
            )
            if halved_grid is not beat_grid:
                beat_grid = refine_constant_bpm_from_onset_envelope(
                    halved_grid, onset_env, env_times
                )
        beat_grid = lattice_intro.repair_chaotic_leading_intro(
            beat_grid, onset_env, env_times
        )

    max_shift_sec = float(max_shift_ms) / 1000.0
    shifts_sec = (
        np.arange(-max_shift_ms, max_shift_ms + 0.5 * step_ms, step_ms) / 1000.0
    )
    bt = beat_grid.beat_times
    ibis = np.diff(bt)
    is_variable = ibis.size > 0 and float(np.max(ibis) - np.min(ibis)) > 0.005

    if per_section and is_variable:
        sections = lattice_core.segment_beats_by_tempo(
            bt, rel_tol=0.06, min_section_beats=12
        )
        if len(sections) > 1:
            new_bt = bt.copy()
            new_db_parts: list[np.ndarray] = []
            db = beat_grid.downbeat_times
            any_shift = False
            for s, e_idx in sections:
                sec_bt = bt[s:e_idx]
                best_shift = lattice_core.optimal_attack_shift_sec(
                    sec_bt, onset_env, env_times, shifts_sec, max_shift_sec
                )
                if abs(best_shift) >= MIN_SHIFT_EPS_SEC:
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
                    if sec_db.size > 0:
                        new_db_parts.append(sec_db)
            if not any_shift:
                return beat_grid
            lift_sec = _near_zero_beat_lift_sec(new_bt)
            lifted_bt = _apply_uniform_lift(new_bt, lift_sec)
            cleaned_bt = beat_grid_mod.clean_beat_times(lifted_bt[lifted_bt >= 0.0])
            if cleaned_bt.size >= 2:
                if new_db_parts:
                    lifted_db = _apply_uniform_lift(
                        np.concatenate(new_db_parts), lift_sec
                    )
                    cleaned_db = beat_grid_mod.clean_beat_times(
                        lifted_db[lifted_db >= 0.0]
                    )
                else:
                    cleaned_db = np.zeros(0, dtype=np.float64)
                cleaned_db = _preserve_beat_zero_parity_downbeats(
                    bt, db, lifted_bt, cleaned_bt, cleaned_db
                )
                return beat_grid_mod.BeatGrid(
                    beat_times=cleaned_bt,
                    downbeat_times=cleaned_db,
                    bpm=beat_grid.bpm,
                    tracker=beat_grid.tracker,
                )

    best_shift = lattice_core.optimal_attack_shift_sec(
        bt, onset_env, env_times, shifts_sec, max_shift_sec
    )
    if abs(best_shift) < MIN_SHIFT_EPS_SEC:
        return beat_grid
    # Preserve a genuine Beat 0 sitting right at t=0 that shifted slightly
    # negative (within BEAT_ZERO_CLAMP_TOL_SEC) by lifting ALL beats/downbeats
    # uniformly so inter-beat intervals stay exact; drop stray pre-beats.
    shifted_raw = beat_grid.beat_times + best_shift
    lift_sec = _near_zero_beat_lift_sec(shifted_raw)
    raw_beats = _apply_uniform_lift(shifted_raw, lift_sec)
    kept_beats = beat_grid_mod.clean_beat_times(raw_beats[raw_beats >= 0.0])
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
        if beat_grid.downbeat_times.size > 0:
            raw_db = _apply_uniform_lift(
                beat_grid.downbeat_times + best_shift, lift_sec
            )
            kept_db = beat_grid_mod.clean_beat_times(raw_db[raw_db >= 0.0])
        else:
            kept_db = beat_grid.downbeat_times
        shifted_downbeats = _preserve_beat_zero_parity_downbeats(
            beat_grid.beat_times,
            beat_grid.downbeat_times,
            raw_beats,
            kept_beats,
            kept_db,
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
    "maybe_halve_doubletime_from_onset_envelope",
    "repair_chaotic_leading_intro",
    "snap_beats_to_onsets",
]
