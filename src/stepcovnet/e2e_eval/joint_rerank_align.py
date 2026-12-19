"""Onset delta application and aux probability re-alignment for joint reranking."""

from __future__ import annotations

import numpy as np

from stepcovnet import beat_tracking
from stepcovnet.generator import joint_rerank_types
from stepcovnet.stage1 import constants as stage1_constants

_SLOTS_PER_BEAT = int(stage1_constants.N_SLOTS)
_ALIGN_TIME_TOL_SEC = 1e-4
_MIN_SLOT_TOL_SEC = 1e-4
_FALLBACK_SLOT_TOL_SEC = 0.005


def local_slot_tol(slot_times: np.ndarray, s_idx: int) -> float:
    """Return half-slot tolerance derived from spacing adjacent to ``s_idx``."""
    n = int(slot_times.size)
    dts = [
        float(slot_times[b] - slot_times[a])
        for a, b in ((s_idx - 1, s_idx), (s_idx, s_idx + 1))
        if a >= 0 and b < n and float(slot_times[b] - slot_times[a]) > 0.0
    ]
    return max(_MIN_SLOT_TOL_SEC, 0.51 * min(dts)) if dts else _FALLBACK_SLOT_TOL_SEC


def _has_nearby_sorted(arr: np.ndarray, target: float, tol: float) -> bool:
    """Return True if any element in sorted ``arr`` lies within ``tol`` of ``target``."""
    if arr.size == 0:
        return False
    pos = int(np.searchsorted(arr, target))
    return any(
        0 <= ci < arr.shape[0] and abs(float(arr[ci]) - target) <= tol
        for ci in (pos - 1, pos)
    )


def apply_window_deltas_to_onsets(
    base_onsets: np.ndarray,
    result: joint_rerank_types.RerankResult,
    slot_times: np.ndarray,
) -> np.ndarray:
    """Apply only reranked add/drop deltas inside active windows onto ``base_onsets``."""
    if result.n_added == 0 and result.n_dropped == 0:
        return base_onsets
    base_flat, sel_flat = result.base_mask.reshape(-1), result.selected_mask.reshape(-1)
    dropped = np.flatnonzero(base_flat & ~sel_flat)
    added = np.flatnonzero(sel_flat & ~base_flat)
    kept = np.asarray(base_onsets, dtype=np.float64).reshape(-1)
    if dropped.size > 0 and kept.size > 0:
        drop_mask = np.zeros((kept.shape[0],), dtype=bool)
        for s_idx in dropped:
            t_tgt = float(slot_times[int(s_idx)])
            best_dt = local_slot_tol(slot_times, int(s_idx))
            best_i = -1
            pos = int(np.searchsorted(kept, t_tgt))
            for ci in (pos - 1, pos):
                if (
                    0 <= ci < kept.shape[0]
                    and not drop_mask[ci]
                    and abs(float(kept[ci]) - t_tgt) <= best_dt
                ):
                    best_dt, best_i = abs(float(kept[ci]) - t_tgt), ci
            if best_i >= 0:
                drop_mask[best_i] = True
        kept = kept[~drop_mask]
    if added.size > 0:
        filtered: list[float] = []
        for s_idx in added:
            t_add = float(slot_times[int(s_idx)])
            tol = local_slot_tol(slot_times, int(s_idx))
            if not _has_nearby_sorted(kept, t_add, tol) and not any(
                abs(p - t_add) <= tol for p in filtered
            ):
                filtered.append(t_add)
        if filtered:
            add_t = np.asarray(filtered, dtype=np.float64)
            return np.sort(np.concatenate([kept, add_t]) if kept.size > 0 else add_t)
    return kept


def align_reranked_aux_probs(
    orig_onsets: np.ndarray,
    new_onsets: np.ndarray,
    orig_probs: np.ndarray | None,
    *,
    slot_prob_grid: np.ndarray | None = None,
    beat_grid: beat_tracking.BeatGrid | None = None,
    default_value: float = 0.0,
) -> np.ndarray | None:
    """Re-align optional per-onset Stage-1 aux probability arrays after reranking."""
    if orig_probs is None:
        return None
    orig_t = np.asarray(orig_onsets, dtype=np.float64).reshape(-1)
    new_t = np.asarray(new_onsets, dtype=np.float64).reshape(-1)
    src = np.asarray(orig_probs, dtype=np.float32).reshape(-1)
    if orig_t.shape[0] == new_t.shape[0] and np.array_equal(orig_t, new_t):
        return src
    if src.shape[0] != orig_t.shape[0]:
        return None
    out = np.full((new_t.shape[0],), float(default_value), dtype=np.float32)
    flat_grid: np.ndarray | None = None
    if slot_prob_grid is not None and beat_grid is not None:
        g = np.asarray(slot_prob_grid, dtype=np.float32)
        if g.ndim == 2 and g.shape[1] == _SLOTS_PER_BEAT:
            flat_grid = g.reshape(-1)
    bt_end = (
        np.asarray(beat_grid.beat_times_with_end, dtype=np.float64).reshape(-1)
        if beat_grid is not None
        else None
    )
    idx_grid = np.arange(bt_end.size, dtype=np.float64) if bt_end is not None else None
    for i, t_val in enumerate(new_t):
        matched = False
        if orig_t.size > 0:
            pos = int(np.searchsorted(orig_t, t_val))
            for cand in (pos - 1, pos):
                if (
                    0 <= cand < orig_t.size
                    and abs(float(orig_t[cand]) - float(t_val)) <= _ALIGN_TIME_TOL_SEC
                ):
                    out[i], matched = src[cand], True
                    break
        if (
            not matched
            and flat_grid is not None
            and bt_end is not None
            and idx_grid is not None
        ):
            s_idx = int(
                round(
                    float(np.interp(float(t_val), bt_end, idx_grid)) * _SLOTS_PER_BEAT
                )
            )
            if 0 <= s_idx < flat_grid.size:
                out[i] = flat_grid[s_idx]
    return out


__all__ = [
    "align_reranked_aux_probs",
    "apply_window_deltas_to_onsets",
    "local_slot_tol",
]
