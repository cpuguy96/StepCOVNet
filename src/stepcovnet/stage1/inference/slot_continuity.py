"""Stage-1 16th-stream continuity and isolated fast triplet-vs-8th collision NMS."""

from __future__ import annotations

import collections.abc

import numpy as np

from stepcovnet.beat_tracking import beat_grid as beat_grid_mod
from stepcovnet.stage1.inference import intro_and_slot_rescue

__all__ = [
    "DEFAULT_ISOLATED_TRIPLET_8TH_MAX_DT_SEC",
    "DEFAULT_ISOLATED_TRIPLET_8TH_PROB_CAP",
    "DEFAULT_STREAM16_HOLE_MIN_PROB",
    "fill_isolated_16th_stream_holes",
    "suppress_isolated_triplet_8th_collisions",
]

DEFAULT_STREAM16_HOLE_MIN_PROB: float = 0.45
DEFAULT_ISOLATED_TRIPLET_8TH_MAX_DT_SEC: float = 0.065
DEFAULT_ISOLATED_TRIPLET_8TH_PROB_CAP: float = 0.65

_N_SLOTS_48: int = 48
_REQUIRED_16TH_SLOTS: tuple[int, ...] = (0, 12, 24, 36)
_TRIPLET_SLOTS: tuple[int, ...] = (8, 16, 32, 40)
_MIXED_TRIPLET_8TH_PAIRS: tuple[tuple[int, int], ...] = ((16, 24), (24, 32))


def fill_isolated_16th_stream_holes(
    probs: np.ndarray,
    allowed_slots: collections.abc.Collection[int] | None,
    *,
    threshold: float = 0.5,
    min_prob: float = DEFAULT_STREAM16_HOLE_MIN_PROB,
    start_beat: int = 0,
) -> np.ndarray:
    """Fill isolated sub-threshold 16th-offbeat holes inside active 16th streams.

    When all four 16th slots ``{0, 12, 24, 36}`` are allowed and a beat already
    has active ``0`` and ``24`` slots (``>= threshold``), promotes an isolated
    near-threshold ``12`` or ``36`` slot in ``[min_prob, threshold)`` if at
    least two of its three immediate 16th-offbeat neighbors are ``>= threshold``.
    Evaluates both offbeats simultaneously from the input array so fills never
    cascade across multi-beat gaps. Beats strictly prior to ``start_beat`` are
    never promoted (preventing synthetic fills from feeding strict intro gating).

    Args:
        probs: Stage-1 slot probability array of shape ``(n_beats, 48)``.
        allowed_slots: Allowed slot indices, or ``None`` when all 48 are allowed.
        threshold: Active onset decoding threshold.
        min_prob: Minimum raw probability required to fill an isolated hole.
        start_beat: First beat index eligible for hole promotion (default ``0``).

    Returns:
        ``probs`` unchanged when inactive or no holes qualify; otherwise a copy
        with qualifying isolated 16th-offbeat holes promoted to ``>= threshold``.
    """
    thr = float(threshold)
    floor = float(min_prob)
    b_start = max(0, int(start_beat))
    if (
        probs.ndim != 2
        or probs.shape[0] == 0
        or probs.shape[1] != _N_SLOTS_48
        or b_start >= int(probs.shape[0])
        or floor <= 0.0
        or floor >= thr
    ):
        return probs
    if allowed_slots is not None:
        al_set = {int(s) for s in allowed_slots}
        if not all(s in al_set for s in _REQUIRED_16TH_SLOTS):
            return probs

    raw = np.asarray(probs, dtype=np.float64)
    finite = np.where(np.isfinite(raw), raw, 0.0)
    p0 = finite[:, 0] >= thr
    p12 = finite[:, 12] >= thr
    p24 = finite[:, 24] >= thr
    p36 = finite[:, 36] >= thr

    prev_p12 = np.concatenate((np.zeros((1,), dtype=bool), p12[:-1]))
    prev_p36 = np.concatenate((np.zeros((1,), dtype=bool), p36[:-1]))
    next_p0 = np.concatenate((p0[1:], np.zeros((1,), dtype=bool)))
    next_p12 = np.concatenate((p12[1:], np.zeros((1,), dtype=bool)))
    next_p36 = np.concatenate((p36[1:], np.zeros((1,), dtype=bool)))

    nbr_12 = prev_p36.astype(np.int8) + p36.astype(np.int8) + prev_p12.astype(np.int8)
    nbr_36 = (
        p12.astype(np.int8)
        + (next_p0 & next_p12).astype(np.int8)
        + next_p36.astype(np.int8)
    )
    fill_12 = p0 & p24 & (~p12) & (finite[:, 12] >= floor) & (nbr_12 >= 2)
    fill_36 = p0 & p24 & (~p36) & (finite[:, 36] >= floor) & (nbr_36 >= 2)
    if b_start > 0:
        fill_12[:b_start] = False
        fill_36[:b_start] = False
    if not (bool(np.any(fill_12)) or bool(np.any(fill_36))):
        return probs

    out = probs.copy()
    fill_val = intro_and_slot_rescue.threshold_floor_for_dtype(thr, out.dtype)
    if bool(np.any(fill_12)):
        out[fill_12, 12] = fill_val
    if bool(np.any(fill_36)):
        out[fill_36, 36] = fill_val
    return out


def suppress_isolated_triplet_8th_collisions(
    active_mask: np.ndarray,
    probs: np.ndarray,
    grid: beat_grid_mod.BeatGrid,
    *,
    prob_cap: float = DEFAULT_ISOLATED_TRIPLET_8TH_PROB_CAP,
    max_dt_sec: float = DEFAULT_ISOLATED_TRIPLET_8TH_MAX_DT_SEC,
) -> np.ndarray:
    """Suppress isolated rapid mixed triplet-vs-8th intra-beat collisions.

    Targets fast-BPM beats where ``8/48`` of a beat is ``< max_dt_sec`` (above
    ``~154 BPM`` at ``65 ms``) and a single isolated beat activates both the
    8th-note center (slot ``24``) and an adjacent triplet slot (``16`` or ``32``)
    while neither neighboring beat contains any active triplet slot
    ``{8, 16, 32, 40}``. Suppresses only the weaker slot in each colliding pair
    (dropping the triplet slot symmetrically on exact ties) when its probability
    falls strictly below ``prob_cap``, leaving genuine multi-beat triplet phrases
    and slow-BPM rhythms untouched.

    Args:
        active_mask: Boolean active slot mask of shape ``(n_beats, 48)``.
        probs: Slot probability array matching ``active_mask.shape``.
        grid: Phase-aligned :class:`BeatGrid` supplying beat durations.
        prob_cap: Upper probability cutoff for suppressing the weaker slot
            (``<= 0.0`` disables).
        max_dt_sec: Maximum ``8/48``-beat duration in seconds to treat as a
            rapid collision (``<= 0.0`` disables).

    Returns:
        Boolean active slot mask with qualifying isolated mixed collisions cleared.
    """
    cap = float(prob_cap)
    dt_lim = float(max_dt_sec)
    if (
        cap <= 0.0
        or dt_lim <= 0.0
        or active_mask.ndim != 2
        or active_mask.shape[0] == 0
        or active_mask.shape[1] != _N_SLOTS_48
        or probs.shape != active_mask.shape
    ):
        return active_mask

    bt = np.asarray(grid.beat_times_with_end, dtype=np.float64).reshape(-1)
    n_beats = int(active_mask.shape[0])
    if bt.size < 2:
        return active_mask

    has_triplet = np.any(active_mask[:, _TRIPLET_SLOTS], axis=1)
    cand_beats = np.flatnonzero(
        active_mask[:, 24] & (active_mask[:, 16] | active_mask[:, 32])
    )
    if cand_beats.size == 0:
        return active_mask

    prob_arr = np.asarray(probs, dtype=np.float64)
    out: np.ndarray | None = None
    for b_i in cand_beats.tolist():
        if b_i + 1 >= bt.size:
            continue
        if (b_i > 0 and bool(has_triplet[b_i - 1])) or (
            b_i + 1 < n_beats and bool(has_triplet[b_i + 1])
        ):
            continue
        dt_slot8 = (float(bt[b_i + 1]) - float(bt[b_i])) * (8.0 / float(_N_SLOTS_48))
        if not (0.0 < dt_slot8 < dt_lim):
            continue
        for s_a, s_b in _MIXED_TRIPLET_8TH_PAIRS:
            cur = active_mask if out is None else out
            if not (bool(cur[b_i, s_a]) and bool(cur[b_i, s_b])):
                continue
            pa = float(prob_arr[b_i, s_a])
            pb = float(prob_arr[b_i, s_b])
            pa_f = pa if np.isfinite(pa) else 0.0
            pb_f = pb if np.isfinite(pb) else 0.0
            # Break exact ties symmetrically by dropping the triplet slot (16 or 32)
            # rather than the 8th-note center (24).
            if pa_f < pb_f or (pa_f == pb_f and s_a != 24):
                weaker_slot, weaker_p = s_a, pa_f
            else:
                weaker_slot, weaker_p = s_b, pb_f
            if weaker_p < cap:
                if out is None:
                    out = active_mask.copy()
                out[b_i, weaker_slot] = False
    return active_mask if out is None else out
