"""Stage-1 disallowed-slot rescue folding, mid-intro gap bridging, and beep rescue."""

from __future__ import annotations

import collections.abc
import math

import numpy as np

from stepcovnet.beat_tracking import beat_grid as beat_grid_mod

__all__ = [
    "DEFAULT_BEEP_INTER_MAX_PROB",
    "DEFAULT_BEEP_MIN_DB",
    "DEFAULT_BEEP_MIN_PROB",
    "DEFAULT_BEEP_PEAK_PROB",
    "DEFAULT_BEEP_SILENCE_DB",
    "DEFAULT_FOLD_DIST_EPS",
    "DEFAULT_FOLD_MAX_DIST",
    "DEFAULT_FOLD_MIN_DISALLOWED_PROB",
    "DEFAULT_GAP_BODY_MIN_PROB",
    "DEFAULT_GAP_BRIDGE_MIN_BEATS",
    "DEFAULT_GAP_BRIDGE_MIN_COV",
    "DEFAULT_GAP_BRIDGE_MIN_DB",
    "DEFAULT_GAP_BRIDGE_PROB",
    "DEFAULT_LEAD_EDGE_MAX_BEATS",
    "DEFAULT_LEAD_EDGE_MIN_DB",
    "DEFAULT_LEAD_EDGE_MIN_PROB",
    "DEFAULT_LEAD_MULTI_MIN_PROB",
    "DEFAULT_LEAD_MULTI_MIN_STRICT",
    "DEFAULT_OPENING_BEAT_MIN_DB",
    "DEFAULT_SHORT_GAP_MAX_BEATS",
    "DEFAULT_SHORT_GAP_MIN_BEATS",
    "DEFAULT_SHORT_GAP_MIN_DB",
    "DEFAULT_SHORT_GAP_MIN_PROB",
    "DEFAULT_SIBLING_INTRO_FLOOR_PROB",
    "DEFAULT_SIBLING_INTRO_MEAN_PROB",
    "DEFAULT_SIBLING_INTRO_MIN_ACTIVE_BEATS",
    "DEFAULT_SIBLING_INTRO_MIN_DB",
    "bridge_mid_intro_gaps",
    "count_active_intro_beats",
    "fold_disallowed_slot_probs",
    "rescue_periodic_prestart_beeps",
    "threshold_floor_for_dtype",
]

DEFAULT_FOLD_MIN_DISALLOWED_PROB: float = 0.08
DEFAULT_FOLD_MAX_DIST: int = 4
DEFAULT_FOLD_DIST_EPS: float = 0.02

DEFAULT_GAP_BRIDGE_MIN_BEATS: int = 4
DEFAULT_GAP_BRIDGE_PROB: float = 0.42
DEFAULT_GAP_BRIDGE_MIN_COV: float = 0.90
DEFAULT_GAP_BRIDGE_MIN_DB: float = -14.0
DEFAULT_GAP_BODY_MIN_PROB: float = 0.65
DEFAULT_SHORT_GAP_MIN_BEATS: int = 2
DEFAULT_SHORT_GAP_MAX_BEATS: int = 3
DEFAULT_SHORT_GAP_MIN_PROB: float = 0.58
DEFAULT_SHORT_GAP_MIN_DB: float = -6.0
DEFAULT_LEAD_EDGE_MAX_BEATS: int = 2
DEFAULT_LEAD_EDGE_MIN_PROB: float = 0.60
DEFAULT_LEAD_EDGE_MIN_DB: float = -6.0
DEFAULT_LEAD_MULTI_MIN_STRICT: int = 4
DEFAULT_LEAD_MULTI_MIN_PROB: float = 0.58
DEFAULT_OPENING_BEAT_MIN_DB: float = -10.0
DEFAULT_SIBLING_INTRO_MIN_ACTIVE_BEATS: int = 10
DEFAULT_SIBLING_INTRO_MEAN_PROB: float = 0.38
DEFAULT_SIBLING_INTRO_MIN_DB: float = -8.0
DEFAULT_SIBLING_INTRO_FLOOR_PROB: float = 0.40
_GAP_BODY_LOOKAHEAD_BEATS: int = 4
_GAP_MIN_STRICT_HITS: int = 2

DEFAULT_BEEP_SILENCE_DB: float = -35.0
DEFAULT_BEEP_MIN_DB: float = -10.0
DEFAULT_BEEP_MIN_PROB: float = 0.20
DEFAULT_BEEP_PEAK_PROB: float = 0.45
DEFAULT_BEEP_INTER_MAX_PROB: float = 0.18
_BEEP_SCAN_MAX_BEATS: int = 20
_BEEP_RMS_MAX_BEATS: int = 24
_BEEP_MIN_RUN_LEN: int = 3
_BEEP_MAX_RUN_LEN_STEP1: int = 4
_BEEP_MAX_RUN_LEN_STEP2: int = 6
_BEEP_MIN_LEADING_SILENT: int = 2


def threshold_floor_for_dtype(threshold: float, dtype: np.dtype) -> float:
    """Return the smallest ``dtype``-representable float that is ``>= threshold``.

    Prevents non-dyadic cutoffs (e.g. ``0.505`` or ``0.45``) from rounding down
    below ``threshold`` when written into a ``float32`` ``decode_probs`` array.
    """
    thr = float(threshold)
    if np.issubdtype(dtype, np.floating):
        cast = np.asarray(thr, dtype=dtype)
        if float(cast) < thr:
            cast = np.nextafter(cast, np.asarray(np.inf, dtype=dtype))
        return float(cast)
    return thr


# Compatibility alias for existing callers/tests.
_threshold_floor_for_dtype = threshold_floor_for_dtype


def _allowed_slot_mask(
    n_slots: int,
    allowed_slots: collections.abc.Collection[int] | None,
) -> np.ndarray:
    """Return boolean mask of shape ``(n_slots,)`` marking valid slots."""
    if allowed_slots is None:
        return np.ones((n_slots,), dtype=bool)
    allowed_set = {int(s) for s in allowed_slots if 0 <= int(s) < n_slots}
    return np.array([s in allowed_set for s in range(n_slots)], dtype=bool)


def _beat_peak_rel_db(
    rms_env: tuple[np.ndarray, np.ndarray, float],
    grid: beat_grid_mod.BeatGrid,
    b0: int,
    b1: int,
) -> np.ndarray:
    """Return per-beat peak RMS in dB relative to ``ref_rms`` across ``[b0, b1)``."""
    b0_i = max(0, int(b0))
    b1_i = max(b0_i, int(b1))
    count = b1_i - b0_i
    out = np.full((count,), -80.0, dtype=np.float64)
    if count == 0:
        return out
    rms, t_rms, ref_rms = rms_env
    ref_rms_f = float(ref_rms)
    bt = np.asarray(grid.beat_times_with_end, dtype=np.float64).reshape(-1)
    if (
        rms.size == 0
        or t_rms.size == 0
        or bt.size < 2
        or not math.isfinite(ref_rms_f)
        or ref_rms_f <= 0.0
    ):
        return out
    end = min(b1_i, int(bt.size) - 1)
    if end <= b0_i:
        return out
    starts = bt[b0_i:end]
    stops = bt[b0_i + 1 : end + 1]
    lo_idx = np.searchsorted(t_rms, starts, side="left")
    hi_idx = np.searchsorted(t_rms, stops, side="left")
    denom = ref_rms_f + 1e-12
    for k, (lo, hi) in enumerate(zip(lo_idx, hi_idx, strict=True)):
        if hi > lo:
            seg = np.asarray(rms[int(lo) : int(hi)], dtype=np.float64)
            finite_seg = seg[np.isfinite(seg)]
            peak = max(0.0, float(np.max(finite_seg))) if finite_seg.size > 0 else 0.0
        else:
            peak = 0.0
        out[k] = 20.0 * math.log10((peak + 1e-12) / denom)
    return out


def fold_disallowed_slot_probs(
    probs: np.ndarray,
    allowed_slots: collections.abc.Collection[int] | None,
    *,
    threshold: float = 0.5,
    min_disallowed_prob: float = DEFAULT_FOLD_MIN_DISALLOWED_PROB,
    max_dist: int = DEFAULT_FOLD_MAX_DIST,
) -> np.ndarray:
    """Rescue swung/micro-timed disallowed-slot peaks onto bracketing allowed slots.

    When Stage-1 places probability mass on a disallowed subdivision (such as
    slot ``38`` or ``39`` between 16th slot ``36`` and 24th slot ``40``) and
    neither bracketing allowed slot within ``max_dist`` slots already meets
    ``threshold``, folds the disallowed mass into the stronger/closer allowed
    neighbor maximizing ``(p[a] + eps) / sqrt(dist)`` (clamped to ``1.0``).
    Requires the disallowed probability to exceed both ``min_disallowed_prob``
    and ``beat_median + min_disallowed_prob`` so flat background floors never
    accumulate across slots.
    """
    if (
        allowed_slots is None
        or probs.ndim != 2
        or probs.shape[0] == 0
        or probs.shape[1] == 0
        or float(min_disallowed_prob) <= 0.0
        or int(max_dist) <= 0
    ):
        return probs

    n_slots = int(probs.shape[1])
    al = sorted({int(s) for s in allowed_slots if 0 <= int(s) < n_slots})
    if not al or len(al) == n_slots:
        return probs

    raw = np.asarray(probs, dtype=np.float64)
    finite_mask = np.isfinite(raw)
    finite_raw = np.where(finite_mask, raw, 0.0)
    n_beats = int(raw.shape[0])
    al_set = set(al)
    min_p = float(min_disallowed_prob)
    beat_floor = np.maximum(min_p, np.median(finite_raw, axis=1) + min_p)
    thr = float(threshold)
    dist_lim = int(max_dist)
    out: np.ndarray | None = None

    for d in range(n_slots):
        if d in al_set:
            continue
        col = finite_raw[:, d]
        rows = np.flatnonzero(finite_mask[:, d] & (col >= beat_floor))
        if rows.size == 0:
            continue
        a_l = max((a for a in al if a < d), default=None)
        a_r = min((a for a in al if a > d), default=None)
        dl = (d - a_l) if a_l is not None else dist_lim + 1
        dr = (a_r - d) if a_r is not None else dist_lim + 1
        use_l = a_l is not None and dl <= dist_lim
        use_r = a_r is not None and dr <= dist_lim
        if not (use_l or use_r):
            continue
        check_next_downbeat = (
            use_l and not use_r and (0 in al_set) and (n_slots - d) <= dist_lim
        )
        gap_lo = max((a_l + 1) if a_l is not None else 0, d - 1)
        gap_hi = min(a_r if a_r is not None else n_slots, d + 2)
        sqrt_dl = math.sqrt(float(dl)) if use_l else 1.0
        sqrt_dr = math.sqrt(float(dr)) if use_r else 1.0
        for bi in rows.tolist():
            if use_l and float(finite_raw[bi, a_l]) >= thr:
                continue
            if use_r and float(finite_raw[bi, a_r]) >= thr:
                continue
            if (
                check_next_downbeat
                and bi + 1 < n_beats
                and float(finite_raw[bi + 1, 0]) >= thr
            ):
                continue
            # Never fold a strict local valley sitting between two distinct peaks.
            vd = float(finite_raw[bi, d])
            if (
                d > 0
                and d + 1 < n_slots
                and vd < float(finite_raw[bi, d - 1])
                and vd < float(finite_raw[bi, d + 1])
            ):
                continue
            # Require a true local peak inside the disallowed gap (prevents
            # monotonic probability shoulders/ramps from accumulating phantoms).
            has_local_peak = False
            for k in range(gap_lo, gap_hi):
                vk = float(finite_raw[bi, k])
                if vk < float(beat_floor[bi]):
                    continue
                ge_l = k == 0 or vk >= float(finite_raw[bi, k - 1])
                ge_r = k + 1 == n_slots or vk >= float(finite_raw[bi, k + 1])
                gt_one = (k > 0 and vk > float(finite_raw[bi, k - 1])) or (
                    k + 1 < n_slots and vk > float(finite_raw[bi, k + 1])
                )
                if ge_l and ge_r and gt_one:
                    has_local_peak = True
                    break
            if not has_local_peak:
                continue
            if use_l and use_r:
                assert a_l is not None and a_r is not None
                sc_l = (float(finite_raw[bi, a_l]) + DEFAULT_FOLD_DIST_EPS) / sqrt_dl
                sc_r = (float(finite_raw[bi, a_r]) + DEFAULT_FOLD_DIST_EPS) / sqrt_dr
                tgt = a_r if (sc_r > sc_l or (sc_r == sc_l and dr < dl)) else a_l
            else:
                tgt = a_l if use_l else a_r
                assert tgt is not None
            if out is None:
                out = raw.copy()
            cur_tgt = float(out[bi, tgt])
            base_tgt = cur_tgt if math.isfinite(cur_tgt) else 0.0
            out[bi, tgt] = min(1.0, base_tgt + float(col[bi]))

    return probs if out is None else out.astype(probs.dtype, copy=False)


def count_active_intro_beats(
    onset_times: np.ndarray,
    grid: beat_grid_mod.BeatGrid,
    *,
    b0: int,
    b1: int,
) -> int:
    """Count unique beat indices in ``[b0, b1)`` containing at least one decoded onset."""
    bt_end = np.asarray(grid.beat_times_with_end, dtype=np.float64).reshape(-1)
    n_beats = max(0, int(bt_end.size) - 1)
    b0_i = max(0, int(b0))
    b1_i = min(n_beats, int(b1))
    times = np.asarray(onset_times, dtype=np.float64).reshape(-1)
    if b1_i <= b0_i or times.size == 0:
        return 0
    intro_ts = times[
        (times >= float(bt_end[b0_i]) - 0.02) & (times < float(bt_end[b1_i]))
    ]
    if intro_ts.size == 0:
        return 0
    b_hits = np.searchsorted(bt_end[b0_i:b1_i], intro_ts, side="right") - 1
    valid = np.clip(b_hits, 0, (b1_i - b0_i) - 1)
    return int(np.unique(valid).size)


def _restore_opening_beat_downbeats(
    decode_probs: np.ndarray,
    valid_raw: np.ndarray,
    slot_mask: np.ndarray,
    dbs: np.ndarray,
    *,
    b0_i: int,
    b1_i: int,
    thr: float,
    rescue_floor: float,
) -> None:
    """Restore earlier ``>= thr`` allowed slots on the earliest active audible intro beat."""
    for bi in range(b0_i, b1_i):
        active_s = np.flatnonzero((decode_probs[bi] >= thr) & slot_mask)
        if active_s.size == 0:
            continue
        first_s = int(active_s[0])
        if first_s > 0 and float(dbs[bi - b0_i]) >= DEFAULT_OPENING_BEAT_MIN_DB:
            earlier = np.arange(valid_raw.shape[1]) < first_s
            decode_probs[bi] = np.where(
                earlier & slot_mask & (valid_raw[bi] >= thr),
                np.maximum(valid_raw[bi], rescue_floor),
                decode_probs[bi],
            )
        break


def bridge_mid_intro_gaps(
    decode_probs: np.ndarray,
    raw_probs: np.ndarray,
    grid: beat_grid_mod.BeatGrid,
    *,
    b0: int,
    b1: int,
    allowed_slots: collections.abc.Collection[int] | None,
    rms_env: tuple[np.ndarray, np.ndarray, float] | None,
    threshold: float = 0.5,
    intro_threshold: float = 0.65,
    sibling_intro_active: bool = False,
    leading_silent_beats: int = 0,
) -> None:
    """Bridge audible mid-intro dropouts and loud leading edges under strict intro gating.

    Operates in-place on ``decode_probs`` strictly within ``[b0, b1)`` and only
    promotes allowed slots:
      1. With ``>= 2`` strict ``>= intro_threshold`` hits inside ``[b0, b1)``:
         - Bridges long contiguous gaps (``>= 4`` beats) bounded on both sides
           by active hits (or a ``>= 0.65`` post-intro body) when ``>= 90%`` of
           gap beats have allowed ``raw_probs >= 0.42`` and peak RMS
           ``>= -14 dB``.
         - Bridges short loud 2–3 beat gaps when every beat has allowed
           ``raw_probs >= 0.58`` and peak RMS ``>= -6 dB``.
         - Rescues loud leading-edge beats prior to ``strict_hits[0]``: either
           a 1–2 beat edge with all beats ``>= 0.60`` and ``>= -6 dB``, or
           individual ``>= 0.58 / >= -6 dB`` leading beats ahead of ``>= 4``
           strict intro hits, restoring all allowed slots ``>= threshold`` on
           rescued beats.
      2. With ``< 2`` strict hits when a higher-density sibling chart already
         decoded an active intro (``sibling_intro_active=True``) and the body
         peak in ``[b1, b1 + 4)`` is ``>= 0.65``: rescues loud active intros
         (``mean(max_p) >= 0.38``, ``min_db >= -8 dB``) at ``raw_probs >= 0.40``.
      3. On the earliest active beat inside ``[b0, b1)`` (if its peak RMS is
         ``>= -10 dB``), restores any earlier allowed slots ``s < first_s``
         with ``raw_probs >= threshold`` so ``intro_threshold`` never amputates
         the opening downbeat of an already-active audible beat.
    """
    if (
        rms_env is None
        or float(intro_threshold) <= float(threshold)
        or raw_probs.ndim != 2
        or raw_probs.shape[0] == 0
    ):
        return

    n_beats, n_slots = int(raw_probs.shape[0]), int(raw_probs.shape[1])
    b0_i = max(0, int(b0))
    b1_i = min(n_beats, int(b1))
    if b1_i <= b0_i:
        return
    slot_mask = _allowed_slot_mask(n_slots, allowed_slots)
    if not bool(np.any(slot_mask)):
        return
    finite_raw = np.where(np.isfinite(raw_probs), raw_probs, 0.0)
    valid_raw = np.where(slot_mask[None, :], finite_raw, 0.0)
    max_p = np.max(valid_raw, axis=1)

    intro_thr = float(intro_threshold)
    thr = float(threshold)
    rescue_floor = _threshold_floor_for_dtype(thr, decode_probs.dtype)
    strict_hits = [bi for bi in range(b0_i, b1_i) if float(max_p[bi]) >= intro_thr]
    body_end = min(n_beats, b1_i + _GAP_BODY_LOOKAHEAD_BEATS)
    body_max = float(np.max(max_p[b1_i:body_end])) if body_end > b1_i else 0.0
    dbs = _beat_peak_rel_db(rms_env, grid, b0_i, body_end)

    if len(strict_hits) < _GAP_MIN_STRICT_HITS:
        sib_off = min(b1_i - b0_i, max(0, int(leading_silent_beats)))
        sib_b0 = b0_i + sib_off
        if (
            sibling_intro_active
            and sib_b0 < b1_i
            and body_max >= DEFAULT_GAP_BODY_MIN_PROB
            and float(np.mean(max_p[sib_b0:b1_i])) >= DEFAULT_SIBLING_INTRO_MEAN_PROB
            and float(np.min(dbs[sib_off : (b1_i - b0_i)]))
            >= DEFAULT_SIBLING_INTRO_MIN_DB
        ):
            decode_probs[sib_b0:b1_i] = np.where(
                valid_raw[sib_b0:b1_i] >= DEFAULT_SIBLING_INTRO_FLOOR_PROB,
                np.maximum(valid_raw[sib_b0:b1_i], rescue_floor),
                decode_probs[sib_b0:b1_i],
            )
        _restore_opening_beat_downbeats(
            decode_probs,
            valid_raw,
            slot_mask,
            dbs,
            b0_i=b0_i,
            b1_i=b1_i,
            thr=thr,
            rescue_floor=rescue_floor,
        )
        return

    anchors = list(strict_hits)
    if body_end > b1_i:
        body_hits = [bi for bi in range(b1_i, body_end) if float(max_p[bi]) >= thr]
        if body_hits and body_max >= DEFAULT_GAP_BODY_MIN_PROB:
            anchors.append(body_hits[0])

    for a_l, a_r in zip(anchors, anchors[1:], strict=False):
        g_lo = a_l + 1
        g_hi = min(a_r, b1_i)
        gap_len = g_hi - g_lo
        if gap_len < DEFAULT_SHORT_GAP_MIN_BEATS:
            continue
        seg_p = max_p[g_lo:g_hi]
        seg_db = dbs[(g_lo - b0_i) : (g_hi - b0_i)]
        if gap_len >= DEFAULT_GAP_BRIDGE_MIN_BEATS:
            if (
                float(np.mean(seg_p >= DEFAULT_GAP_BRIDGE_PROB))
                >= DEFAULT_GAP_BRIDGE_MIN_COV
                and float(np.min(seg_db)) >= DEFAULT_GAP_BRIDGE_MIN_DB
            ):
                decode_probs[g_lo:g_hi] = np.where(
                    valid_raw[g_lo:g_hi] >= DEFAULT_GAP_BRIDGE_PROB,
                    np.maximum(valid_raw[g_lo:g_hi], rescue_floor),
                    decode_probs[g_lo:g_hi],
                )
        elif (
            DEFAULT_SHORT_GAP_MIN_BEATS <= gap_len <= DEFAULT_SHORT_GAP_MAX_BEATS
            and float(np.min(seg_p)) >= DEFAULT_SHORT_GAP_MIN_PROB
            and float(np.min(seg_db)) >= DEFAULT_SHORT_GAP_MIN_DB
        ):
            decode_probs[g_lo:g_hi] = np.where(
                valid_raw[g_lo:g_hi] >= DEFAULT_SHORT_GAP_MIN_PROB,
                np.maximum(valid_raw[g_lo:g_hi], rescue_floor),
                decode_probs[g_lo:g_hi],
            )

    lead_len = strict_hits[0] - b0_i
    if 0 < lead_len <= DEFAULT_LEAD_EDGE_MAX_BEATS:
        l_hi = strict_hits[0]
        if (
            float(np.min(max_p[b0_i:l_hi])) >= DEFAULT_LEAD_EDGE_MIN_PROB
            and float(np.min(dbs[:lead_len])) >= DEFAULT_LEAD_EDGE_MIN_DB
        ):
            decode_probs[b0_i:l_hi] = np.where(
                valid_raw[b0_i:l_hi] >= thr,
                np.maximum(valid_raw[b0_i:l_hi], rescue_floor),
                decode_probs[b0_i:l_hi],
            )
    elif (
        lead_len > DEFAULT_LEAD_EDGE_MAX_BEATS
        and len(strict_hits) >= DEFAULT_LEAD_MULTI_MIN_STRICT
    ):
        for bi in range(b0_i, strict_hits[0]):
            if (
                float(max_p[bi]) >= DEFAULT_LEAD_MULTI_MIN_PROB
                and float(dbs[bi - b0_i]) >= DEFAULT_LEAD_EDGE_MIN_DB
            ):
                decode_probs[bi] = np.where(
                    valid_raw[bi] >= thr,
                    np.maximum(valid_raw[bi], rescue_floor),
                    decode_probs[bi],
                )
    _restore_opening_beat_downbeats(
        decode_probs,
        valid_raw,
        slot_mask,
        dbs,
        b0_i=b0_i,
        b1_i=b1_i,
        thr=thr,
        rescue_floor=rescue_floor,
    )


def rescue_periodic_prestart_beeps(
    decode_probs: np.ndarray,
    raw_probs: np.ndarray,
    grid: beat_grid_mod.BeatGrid,
    *,
    b0: int,
    allowed_slots: collections.abc.Collection[int] | None,
    rms_env: tuple[np.ndarray, np.ndarray, float] | None,
    threshold: float = 0.5,
) -> None:
    """Rescue isolated periodic pre-start count-in beeps in digital silence.

    Operates in-place on ``decode_probs``. Targets tracks that open with digital
    silence (``>= 2`` of the first 4 beats ``< -35 dB``) followed by an isolated
    periodic arithmetic run of ``>= 3`` loud on-beat beeps (``step in (2, 1)``,
    ``raw_probs[b, 0] >= 0.20``, peak run prob ``>= 0.45``, beat peak
    ``>= -10 dB``, with silent/quiet inter-beat spacing) strictly prior to the
    first decoded musical note.
    """
    if rms_env is None or raw_probs.ndim != 2 or raw_probs.shape[0] == 0:
        return
    n_beats, n_slots = int(raw_probs.shape[0]), int(raw_probs.shape[1])
    b0_i = max(0, int(b0))
    if b0_i >= n_beats:
        return
    slot_mask = _allowed_slot_mask(n_slots, allowed_slots)
    if not bool(slot_mask[0]):
        return

    thr = float(threshold)
    first_b: int | None = None
    for bi in range(b0_i, n_beats):
        if bool(np.any(decode_probs[bi, slot_mask] >= thr)):
            first_b = bi
            break
    if first_b is None or first_b <= b0_i + 4:
        return

    scan_rms_end = min(n_beats, b0_i + _BEEP_RMS_MAX_BEATS)
    dbs = _beat_peak_rel_db(rms_env, grid, b0_i, scan_rms_end)
    if (
        dbs.size < 8
        or int(np.sum(dbs[:4] < DEFAULT_BEEP_SILENCE_DB)) < _BEEP_MIN_LEADING_SILENT
    ):
        return

    finite_raw = np.where(np.isfinite(raw_probs), raw_probs, 0.0)
    cand_end = min(first_b, n_beats, b0_i + _BEEP_SCAN_MAX_BEATS)
    cand_b = [
        bi
        for bi in range(b0_i, cand_end)
        if float(finite_raw[bi, 0]) >= DEFAULT_BEEP_MIN_PROB
        and float(dbs[bi - b0_i]) >= DEFAULT_BEEP_MIN_DB
    ]
    if len(cand_b) < _BEEP_MIN_RUN_LEN:
        return

    max_p = np.max(np.where(slot_mask[None, :], finite_raw, 0.0), axis=1)
    cand_set = set(cand_b)
    rescued: set[int] = set()
    for step in (2, 1):
        max_len = _BEEP_MAX_RUN_LEN_STEP2 if step == 2 else _BEEP_MAX_RUN_LEN_STEP1
        for b_start in cand_b:
            if (b_start - step) in cand_set:
                continue
            run = [b_start]
            cur = b_start + step
            while cur in cand_set:
                run.append(cur)
                cur += step
            if not (_BEEP_MIN_RUN_LEN <= len(run) <= max_len):
                continue
            if max(float(finite_raw[bi, 0]) for bi in run) < DEFAULT_BEEP_PEAK_PROB:
                continue
            tail_next = run[-1] + 1
            if (
                tail_next >= first_b
                or float(max_p[tail_next]) >= DEFAULT_BEEP_INTER_MAX_PROB
            ):
                continue
            if step == 2:
                isolated = all(
                    float(max_p[br + 1]) < DEFAULT_BEEP_INTER_MAX_PROB
                    for br in run[:-1]
                )
            else:
                off0 = run[0] - b0_i
                isolated = (
                    off0 >= 2
                    and float(dbs[off0 - 1]) < DEFAULT_BEEP_SILENCE_DB
                    and float(dbs[off0 - 2]) < DEFAULT_BEEP_SILENCE_DB
                )
            if isolated:
                rescued.update(run)

    rescue_floor = _threshold_floor_for_dtype(thr, decode_probs.dtype)
    for bi in rescued:
        cur_val = float(decode_probs[bi, 0])
        decode_probs[bi, 0] = (
            max(cur_val, rescue_floor) if math.isfinite(cur_val) else rescue_floor
        )
