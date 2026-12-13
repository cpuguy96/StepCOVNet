"""Global octave-aware beat-grid regularization and beat tracker entrypoints."""

from __future__ import annotations

import pathlib
import warnings

import librosa
import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.beat_tracking import lattice, onset_models
from stepcovnet.beat_tracking.beat_this import model as beat_this_model
from stepcovnet.core import constants


def beat_this_available() -> bool:
    """Check whether Beat This! inference is available.

    Returns:
        Always ``True``, since Beat This! is built into StepCOVNet with no extra
        packages.
    """
    return True


def estimate_beats_beat_this(
    audio_path: str,
    *,
    device: str | torch.device = "auto",
    checkpoint_path: str = beat_this_model.DEFAULT_CHECKPOINT,
    float16: bool | None = None,
) -> beat_grid_mod.BeatGrid:
    """Estimate beats and downbeats using the built-in Beat This! model.

    Args:
        audio_path: Path to the input audio file.
        device: Target compute device (``"auto"``, ``"cuda"``, ``"mps"``, ``"cpu"``).
        checkpoint_path: Pretrained Beat This! checkpoint identifier, URL, or
            local file path (default ``"final0"``).
        float16: Enable fp16 autocast during transformer inference (defaults to
            ``True`` on CUDA and ``False`` elsewhere).

    Returns:
        :class:`BeatGrid` populated with neural beat and downbeat timestamps.

    Raises:
        ValueError: If fewer than two beats are detected or the checkpoint
            cannot be loaded.
    """
    resolved = runtime.resolve_device(None if device == "auto" else device)
    use_fp16 = (resolved.type == "cuda") if float16 is None else bool(float16)
    phase1_cache = onset_models.get_active_phase1_audio_cache()
    pred_fn = beat_this_model.predict_beats_from_audio
    if (
        phase1_cache is not None
        and getattr(pred_fn, "__module__", "") == beat_this_model.__name__
    ):
        waveform, sr = runtime.load_mono_audio_cached(
            str(audio_path),
            sr=beat_this_model.BEAT_THIS_SR,
            load_fn=beat_this_model.librosa.load,
        )
        beat_logits, downbeat_logits = beat_this_model.predict_logits_from_waveform(
            waveform,
            int(sr),
            checkpoint_path=checkpoint_path,
            device=resolved,
            float16=use_fp16,
        )
        if checkpoint_path == beat_this_model.DEFAULT_CHECKPOINT:
            probs = torch.sigmoid(
                torch.stack([beat_logits.float(), downbeat_logits.float()], dim=-1)
            )
            phase1_cache["beat_this_act"][str(audio_path)] = (
                probs.detach().cpu().numpy().astype(np.float32)
            )
        raw_beats, raw_downbeats = beat_this_model.postprocess_minimal(
            beat_logits,
            downbeat_logits,
            fps=beat_this_model.BEAT_THIS_FPS,
            sub_frame=True,
        )
    else:
        raw_beats, raw_downbeats = pred_fn(
            str(audio_path),
            checkpoint_path=checkpoint_path,
            device=resolved,
            float16=use_fp16,
        )
    beats = beat_grid_mod.clean_beat_times(np.asarray(raw_beats, dtype=np.float64))
    downbeats = beat_grid_mod.clean_beat_times(
        np.asarray(raw_downbeats, dtype=np.float64)
    )
    if beats.size < 2:
        raise ValueError(
            f"beat_this detected fewer than 2 beats for {audio_path!r} (got {beats.size})."
        )
    return beat_grid_mod.BeatGrid(
        beat_times=beats,
        downbeat_times=downbeats,
        bpm=beat_grid_mod.robust_bpm_from_beats(beats),
        tracker=beat_grid_mod.TRACKER_BEAT_THIS,
    )


def estimate_beats_librosa(audio_path: str) -> beat_grid_mod.BeatGrid:
    """Estimate beats from raw audio using ``librosa.beat.beat_track``.

    Args:
        audio_path: Path to the input audio file.

    Returns:
        :class:`BeatGrid` populated with ``librosa`` beat timestamps.

    Raises:
        ValueError: If tempo or beats cannot be estimated.
    """
    y, sr = beat_grid_mod.load_mono_audio_cached(audio_path, sr=constants.TARGET_SR)
    tempo, beat_times = librosa.beat.beat_track(y=y, sr=sr, units="time")
    beats = beat_grid_mod.clean_beat_times(np.asarray(beat_times, dtype=np.float64))
    tempo_f = float(np.atleast_1d(tempo)[0])
    if beats.size < 2 or not (tempo_f > 0.0 and np.isfinite(tempo_f)):
        raise ValueError(
            f"librosa could not estimate a valid beat grid for {audio_path!r}."
        )
    median_ibi = float(np.median(np.diff(beats)))
    bpm = 60.0 / max(median_ibi, 1e-6)
    return beat_grid_mod.BeatGrid(
        beat_times=beats,
        downbeat_times=np.zeros(0, dtype=np.float64),
        bpm=bpm,
        tracker=beat_grid_mod.TRACKER_LIBROSA,
    )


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


def _has_multiple_steady_tempos(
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
    (including per-section octave-flicker unification and ``> 250 BPM``
    double-time folding) while leaving unstructured rubato sections untouched.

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
    resid_all = np.abs(bt - (anchor_t + k_all * ibi))
    inlier_mask = resid_all <= float(inlier_tol_sec)
    inlier_fraction = float(np.mean(inlier_mask))
    k_span = (
        int(np.floor((bt[-1] - anchor_t) / ibi))
        - int(np.ceil((bt[0] - anchor_t) / ibi))
        + 1
    )
    lattice_coverage = float(np.unique(k_all[inlier_mask]).size) / float(max(1, k_span))
    global_accepted = global_fit_ok and (
        inlier_fraction >= float(min_inlier_fraction)
        or (
            lattice_coverage >= float(min_inlier_fraction)
            and inlier_fraction >= float(min_inlier_fraction) - 0.08
        )
    )
    octave_global_used = False
    trimmed_global_used = False

    if not global_accepted:
        db_all = np.asarray(beat_grid.downbeat_times, dtype=np.float64).reshape(-1)
        oct_fit = (
            fit_octave_aware_global_lattice(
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
            if len(sections) <= 1 or not _has_multiple_steady_tempos(
                bt, sections, octave_aware=octave_aware
            ):
                trimmed_fit = fit_outlier_trimmed_global_lattice(
                    bt, inlier_tol_sec=inlier_tol_sec
                )
                if trimmed_fit is not None:
                    ibi, anchor_t = trimmed_fit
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
                for s, e_idx in sections:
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
                        sec_min_inlier = min(0.75, float(min_inlier_fraction))
                        sec_reg = regularize_beat_grid(
                            sec_grid,
                            inlier_tol_sec=inlier_tol_sec,
                            min_inlier_fraction=sec_min_inlier,
                            integer_bpm_tol=integer_bpm_tol,
                            piecewise_sections=False,
                            octave_aware=False,
                        )
                        sec_oct_fit: tuple[float, float] | None = None
                        if octave_aware and sec_reg is sec_grid:
                            sec_oct_fit = fit_octave_aware_global_lattice(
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
                                if octave_aware and sec_reg.bpm > 250.0:
                                    sec_ibi = 60.0 / max(float(sec_reg.bpm), 1e-6)
                                    folded_ibi, folded_anchor = (
                                        choose_musical_octave_and_phase(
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

                    if merged_beats_parts and sb.size > 0:
                        min_t = float(merged_beats_parts[-1][-1]) + 0.05
                        sb = sb[sb >= min_t]
                        sd = sd[sd >= min_t]
                    if sb.size > 0:
                        merged_beats_parts.append(sb)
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
        and float(np.mean(ibis <= 0.60 * ibi)) >= 0.08
    ):
        db_all = np.asarray(beat_grid.downbeat_times, dtype=np.float64).reshape(-1)
        oct_fit = fit_octave_aware_global_lattice(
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
        ibi, anchor_t = choose_musical_octave_and_phase(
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


def estimate_beats(
    audio_path: str,
    *,
    tracker: str = beat_grid_mod.TRACKER_AUTO,
    device: str | torch.device = "auto",
    snap_to_onsets: bool = False,
    regularize_tempo: bool = True,
) -> beat_grid_mod.BeatGrid:
    """Estimate a :class:`BeatGrid` from raw audio using the selected backend.

    In ``"auto"`` mode, uses the built-in ``beat_this`` model and falls back
    gracefully to ``librosa`` with a warning if the Beat This! checkpoint
    cannot be loaded (for example, in an offline environment without cached
    weights).

    Args:
        audio_path: Path to the input audio file.
        tracker: Backend selector: ``"auto"`` (uses the built-in ``beat_this``
            tracker with offline ``librosa`` fallback), ``"beat_this"``, or
            ``"librosa"``.
        device: Compute device forwarded to ``beat_this``.
        snap_to_onsets: If True, apply :func:`snap_beats_to_onsets` to correct
            constant beat-annotation phase bias.
        regularize_tempo: If True (default), apply :func:`regularize_beat_grid`
            to recover exact constant BPM and bridge dropped beats on steady
            songs while leaving variable-tempo songs untouched.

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
        grid = estimate_beats_beat_this(audio_path, device=device)
    elif tracker == beat_grid_mod.TRACKER_LIBROSA:
        grid = estimate_beats_librosa(audio_path)
    elif beat_grid_mod.resolve_facade_hook(
        "beat_this_available", beat_this_available
    )():
        try:
            grid = estimate_beats_beat_this(audio_path, device=device)
        except beat_this_model.BeatThisCheckpointError as exc:
            warnings.warn(
                f"Falling back to librosa beat tracker because Beat This! "
                f"checkpoint could not be loaded: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            grid = estimate_beats_librosa(audio_path)
    else:
        grid = estimate_beats_librosa(audio_path)

    if regularize_tempo:
        duration_sec: float | None = None
        if pathlib.Path(audio_path).is_file():
            try:
                duration_sec = float(librosa.get_duration(path=audio_path))
            except Exception:  # noqa: BLE001
                duration_sec = None
        grid = regularize_beat_grid(grid, audio_duration_sec=duration_sec)

    if snap_to_onsets:
        grid = beat_grid_mod.resolve_facade_hook(
            "snap_beats_to_onsets", lattice.snap_beats_to_onsets
        )(grid, audio_path)
    return grid


__all__ = [
    "harmonic_ibi_fraction",
    "choose_musical_octave_and_phase",
    "fit_octave_aware_global_lattice",
    "fit_outlier_trimmed_global_lattice",
    "regularize_beat_grid",
    "beat_this_available",
    "estimate_beats_beat_this",
    "estimate_beats_librosa",
    "estimate_beats",
]
