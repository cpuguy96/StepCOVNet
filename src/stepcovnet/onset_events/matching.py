"""Hungarian assignment between prediction slots and ground-truth onsets."""

import dataclasses

import numpy as np
import scipy.optimize

DEFAULT_TOLERANCE_SEC = 0.02

_LARGE_COST = 1e6


@dataclasses.dataclass
class MatchResult:
    """Hungarian match between prediction slots and ground-truth onsets.

    Attributes:
        matched_pred_indices: Matched prediction slot indices per batch item;
            shape ``(batch, max_matches)`` with unused entries set to ``-1``.
        matched_gt_indices: Matched ground-truth slot indices per batch item;
            same shape as ``matched_pred_indices``.
        num_matches: Count of valid matches per batch item; shape ``(batch,)``.
        pred_unmatched_mask: True where a prediction slot has no GT match;
            shape ``(batch, num_queries)``.
        gt_unmatched_mask: True where a valid GT onset has no prediction match;
            shape ``(batch, n_max_onsets)``; padded GT positions are always False.
    """

    matched_pred_indices: np.ndarray
    matched_gt_indices: np.ndarray
    num_matches: np.ndarray
    pred_unmatched_mask: np.ndarray
    gt_unmatched_mask: np.ndarray


def _as_batch(
    pred_times: np.ndarray,
    gt_times: np.ndarray,
    gt_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    """Ensure inputs have a leading batch dimension."""
    pred = np.asarray(pred_times, dtype=np.float64)
    gt = np.asarray(gt_times, dtype=np.float64)
    mask = np.asarray(gt_mask, dtype=np.float64)

    if pred.ndim == 1:
        pred = pred[np.newaxis, :]
    if gt.ndim == 1:
        gt = gt[np.newaxis, :]
    if mask.ndim == 1:
        mask = mask[np.newaxis, :]

    if pred.ndim != 2 or gt.ndim != 2 or mask.ndim != 2:
        raise ValueError("pred_times, gt_times, and gt_mask must be 1D or 2D arrays")

    batch_size, num_queries = pred.shape
    _, n_max = gt.shape
    if gt.shape[0] != batch_size or mask.shape != gt.shape:
        raise ValueError(
            "pred_times, gt_times, and gt_mask batch dimensions must match"
        )

    return pred, gt, mask, batch_size, num_queries, n_max


def _assign_single_l1(
    pred_times: np.ndarray,
    gt_times: np.ndarray,
    gt_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Run Hungarian assignment on raw L1 cost for training-time pairing."""
    num_queries = pred_times.shape[0]
    n_max = gt_times.shape[0]
    max_matches = min(num_queries, n_max)

    valid_gt = gt_mask.astype(bool)
    gt_slot_indices = np.flatnonzero(valid_gt)
    num_valid_gt = gt_slot_indices.size

    matched_pred = np.full(max_matches, -1, dtype=np.int32)
    matched_gt = np.full(max_matches, -1, dtype=np.int32)
    pred_unmatched = np.ones(num_queries, dtype=bool)
    gt_unmatched = np.zeros(n_max, dtype=bool)

    if num_valid_gt == 0:
        return matched_pred, matched_gt, 0, pred_unmatched, gt_unmatched

    gt_values = gt_times[gt_slot_indices]
    diff = np.abs(pred_times[:, np.newaxis] - gt_values[np.newaxis, :])

    row_ind, col_ind = scipy.optimize.linear_sum_assignment(diff)

    gt_unmatched[valid_gt] = True

    match_count = 0
    for row, col in zip(row_ind, col_ind, strict=False):
        gt_slot = int(gt_slot_indices[col])
        matched_pred[match_count] = int(row)
        matched_gt[match_count] = gt_slot
        pred_unmatched[row] = False
        gt_unmatched[gt_slot] = False
        match_count += 1

    return matched_pred, matched_gt, match_count, pred_unmatched, gt_unmatched


def _match_single_dense(
    pred_times: np.ndarray,
    gt_values: np.ndarray,
    gt_slot_indices: np.ndarray,
    matched_pred: np.ndarray,
    matched_gt: np.ndarray,
    pred_unmatched: np.ndarray,
    gt_unmatched: np.ndarray,
    tolerance_sec: float,
) -> int:
    """Run full dense Hungarian assignment (used for non-finite edge cases)."""
    diff = np.abs(pred_times[:, np.newaxis] - gt_values[np.newaxis, :])
    cost = np.where(diff <= tolerance_sec, diff, _LARGE_COST)
    row_ind, col_ind = scipy.optimize.linear_sum_assignment(cost)
    match_count = 0
    for row, col in zip(row_ind, col_ind, strict=False):
        if diff[row, col] <= tolerance_sec:
            gt_slot = int(gt_slot_indices[col])
            matched_pred[match_count] = int(row)
            matched_gt[match_count] = gt_slot
            pred_unmatched[row] = False
            gt_unmatched[gt_slot] = False
            match_count += 1
    return match_count


def _match_single(
    pred_times: np.ndarray,
    gt_times: np.ndarray,
    gt_mask: np.ndarray,
    tolerance_sec: float,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Run exact Hungarian matching for one batch item via 1D component decomposition."""
    num_queries = pred_times.shape[0]
    n_max = gt_times.shape[0]
    max_matches = min(num_queries, n_max)

    valid_gt = gt_mask.astype(bool)
    gt_slot_indices = np.flatnonzero(valid_gt)
    num_valid_gt = gt_slot_indices.size

    matched_pred = np.full(max_matches, -1, dtype=np.int32)
    matched_gt = np.full(max_matches, -1, dtype=np.int32)
    pred_unmatched = np.ones(num_queries, dtype=bool)
    gt_unmatched = np.zeros(n_max, dtype=bool)

    if num_valid_gt == 0 or num_queries == 0:
        if num_valid_gt > 0:
            gt_unmatched[valid_gt] = True
        return matched_pred, matched_gt, 0, pred_unmatched, gt_unmatched

    gt_values = gt_times[gt_slot_indices]
    gt_unmatched[valid_gt] = True

    if not (np.all(np.isfinite(pred_times)) and np.all(np.isfinite(gt_values))):
        match_count = _match_single_dense(
            pred_times,
            gt_values,
            gt_slot_indices,
            matched_pred,
            matched_gt,
            pred_unmatched,
            gt_unmatched,
            tolerance_sec,
        )
        return matched_pred, matched_gt, match_count, pred_unmatched, gt_unmatched

    p_order = (
        np.argsort(pred_times, kind="mergesort")
        if num_queries > 1 and np.any(np.diff(pred_times) < 0.0)
        else None
    )
    g_order = (
        np.argsort(gt_values, kind="mergesort")
        if num_valid_gt > 1 and np.any(np.diff(gt_values) < 0.0)
        else None
    )
    p_s = pred_times[p_order] if p_order is not None else pred_times
    g_s = gt_values[g_order] if g_order is not None else gt_values
    p_list = p_s.tolist()
    g_list = g_s.tolist()
    p_idx_list = p_order.tolist() if p_order is not None else None
    g_slots_ordered = (
        gt_slot_indices[g_order] if g_order is not None else gt_slot_indices
    )
    g_slot_list = g_slots_ordered.tolist()

    tol = float(tolerance_sec)
    # Add tiny margin only for component-boundary splitting; exact check runs per pair.
    split_tol = tol * (1.0 + 1e-12) + 1e-15

    pi = 0
    gi = 0
    match_count = 0
    while pi < num_queries and gi < num_valid_gt:
        pv = p_list[pi]
        gv = g_list[gi]
        if pv < gv - split_tol:
            pi += 1
            continue
        if gv < pv - split_tol:
            gi += 1
            continue
        # Start connected component covering all edges within tolerance.
        p_start = pi
        g_start = gi
        p_end = pi + 1
        g_end = gi + 1
        while True:
            extended = False
            g_last = g_list[g_end - 1]
            while p_end < num_queries and p_list[p_end] - g_last <= split_tol:
                p_end += 1
                extended = True
            p_last = p_list[p_end - 1]
            while g_end < num_valid_gt and g_list[g_end] - p_last <= split_tol:
                g_end += 1
                extended = True
            if not extended:
                break
        pi = p_end
        gi = g_end

        np_c = p_end - p_start
        ng_c = g_end - g_start
        if np_c == 1 and ng_c == 1:
            if abs(p_list[p_start] - g_list[g_start]) <= tol:
                p_orig = p_idx_list[p_start] if p_idx_list is not None else p_start
                g_slot = g_slot_list[g_start]
                matched_pred[match_count] = p_orig
                matched_gt[match_count] = g_slot
                pred_unmatched[p_orig] = False
                gt_unmatched[g_slot] = False
                match_count += 1
        elif np_c == 1:
            pv0 = p_list[p_start]
            best_d = abs(pv0 - g_list[g_start])
            best_g = g_start
            for gj in range(g_start + 1, g_end):
                d_cur = abs(pv0 - g_list[gj])
                if d_cur < best_d:
                    best_d = d_cur
                    best_g = gj
            if best_d <= tol:
                p_orig = p_idx_list[p_start] if p_idx_list is not None else p_start
                g_slot = g_slot_list[best_g]
                matched_pred[match_count] = p_orig
                matched_gt[match_count] = g_slot
                pred_unmatched[p_orig] = False
                gt_unmatched[g_slot] = False
                match_count += 1
        elif ng_c == 1:
            gv0 = g_list[g_start]
            best_d = abs(p_list[p_start] - gv0)
            best_p = p_start
            for pj in range(p_start + 1, p_end):
                d_cur = abs(p_list[pj] - gv0)
                if d_cur < best_d:
                    best_d = d_cur
                    best_p = pj
            if best_d <= tol:
                p_orig = p_idx_list[best_p] if p_idx_list is not None else best_p
                g_slot = g_slot_list[g_start]
                matched_pred[match_count] = p_orig
                matched_gt[match_count] = g_slot
                pred_unmatched[p_orig] = False
                gt_unmatched[g_slot] = False
                match_count += 1
        else:
            p_sub = p_s[p_start:p_end]
            g_sub = g_s[g_start:g_end]
            diff = np.abs(p_sub[:, np.newaxis] - g_sub[np.newaxis, :])
            cost = np.where(diff <= tol, diff, _LARGE_COST)
            row_ind, col_ind = scipy.optimize.linear_sum_assignment(cost)
            for row, col in zip(row_ind, col_ind, strict=False):
                if diff[row, col] <= tol:
                    p_pos = p_start + int(row)
                    g_pos = g_start + int(col)
                    p_orig = p_idx_list[p_pos] if p_idx_list is not None else p_pos
                    g_slot = g_slot_list[g_pos]
                    matched_pred[match_count] = p_orig
                    matched_gt[match_count] = g_slot
                    pred_unmatched[p_orig] = False
                    gt_unmatched[g_slot] = False
                    match_count += 1

    return matched_pred, matched_gt, match_count, pred_unmatched, gt_unmatched


def match_onsets_numpy(
    pred_times: np.ndarray,
    gt_times: np.ndarray,
    gt_mask: np.ndarray,
    tolerance_sec: float = DEFAULT_TOLERANCE_SEC,
    pred_confidence: np.ndarray | None = None,
) -> MatchResult:
    """Assign prediction slots to ground-truth onsets within a time tolerance.

    Uses the Hungarian algorithm on per-pair absolute time error. Only pairs with
    ``|pred_time - gt_time| <= tolerance_sec`` are valid matches.

    Args:
        pred_times: Predicted onset times in seconds; shape ``(num_queries,)`` or
            ``(batch, num_queries)``.
        gt_times: Ground-truth onset times in seconds; shape ``(n_max_onsets,)`` or
            ``(batch, n_max_onsets)``.
        gt_mask: Mask marking real GT onsets (1) vs padding (0); same shape as
            ``gt_times``.
        tolerance_sec: Maximum allowed absolute time error for a valid match.
        pred_confidence: Optional prediction confidences; accepted for API
            compatibility but not used in v1 matching cost.

    Returns:
        ``MatchResult`` with matched indices and unmatched masks per batch item.
    """
    _ = pred_confidence
    if tolerance_sec < 0:
        raise ValueError("tolerance_sec must be non-negative")

    pred, gt, mask, batch_size, num_queries, n_max = _as_batch(
        pred_times, gt_times, gt_mask
    )
    max_matches = min(num_queries, n_max)

    matched_pred_indices = np.full((batch_size, max_matches), -1, dtype=np.int32)
    matched_gt_indices = np.full((batch_size, max_matches), -1, dtype=np.int32)
    num_matches = np.zeros(batch_size, dtype=np.int32)
    pred_unmatched_mask = np.ones((batch_size, num_queries), dtype=bool)
    gt_unmatched_mask = np.zeros((batch_size, n_max), dtype=bool)

    for batch_idx in range(batch_size):
        (
            matched_pred_indices[batch_idx],
            matched_gt_indices[batch_idx],
            num_matches[batch_idx],
            pred_unmatched_mask[batch_idx],
            gt_unmatched_mask[batch_idx],
        ) = _match_single(
            pred[batch_idx],
            gt[batch_idx],
            mask[batch_idx],
            tolerance_sec,
        )

    return MatchResult(
        matched_pred_indices=matched_pred_indices,
        matched_gt_indices=matched_gt_indices,
        num_matches=num_matches,
        pred_unmatched_mask=pred_unmatched_mask,
        gt_unmatched_mask=gt_unmatched_mask,
    )


def _assign_single_ordered(
    pred_times: np.ndarray,
    gt_times: np.ndarray,
    gt_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Pair query slot ``i`` with the ``i``-th valid GT onset sorted by time."""
    num_queries = pred_times.shape[0]
    n_max = gt_times.shape[0]
    max_matches = min(num_queries, n_max)

    valid_gt = gt_mask.astype(bool)
    gt_slot_indices = np.flatnonzero(valid_gt)
    if gt_slot_indices.size:
        order = np.argsort(gt_times[gt_slot_indices])
        gt_slot_indices = gt_slot_indices[order]

    num_valid_gt = gt_slot_indices.size
    num_pairs = min(num_queries, num_valid_gt)

    matched_pred = np.full(max_matches, -1, dtype=np.int32)
    matched_gt = np.full(max_matches, -1, dtype=np.int32)
    pred_unmatched = np.ones(num_queries, dtype=bool)
    gt_unmatched = np.zeros(n_max, dtype=bool)

    for pair_idx in range(num_pairs):
        matched_pred[pair_idx] = pair_idx
        gt_slot = int(gt_slot_indices[pair_idx])
        matched_gt[pair_idx] = gt_slot
        pred_unmatched[pair_idx] = False

    for gt_idx in range(num_pairs, num_valid_gt):
        gt_unmatched[int(gt_slot_indices[gt_idx])] = True

    return matched_pred, matched_gt, num_pairs, pred_unmatched, gt_unmatched


def assign_onset_pairs_ordered_numpy(
    pred_times: np.ndarray,
    gt_times: np.ndarray,
    gt_mask: np.ndarray,
    pred_confidence: np.ndarray | None = None,
) -> MatchResult:
    """Assign query slot ``i`` to the ``i``-th valid GT onset sorted by time.

    Matches the uniform query-time grid in :class:`~stepcovnet.onset_events.models.QuerySpreadTimeNorm`
    and avoids Hungarian reassignment churn during training when predictions cross.

    Args:
        pred_times: Predicted onset times in seconds; shape ``(num_queries,)`` or
            ``(batch, num_queries)``.
        gt_times: Ground-truth onset times in seconds; shape ``(n_max_onsets,)`` or
            ``(batch, n_max_onsets)``.
        gt_mask: Mask marking real GT onsets (1) vs padding (0); same shape as
            ``gt_times``.
        pred_confidence: Optional prediction confidences; accepted for API
            compatibility but not used in assignment.

    Returns:
        ``MatchResult`` with the same fields as :func:`match_onsets_numpy`.
    """
    _ = pred_confidence
    pred, gt, mask, batch_size, num_queries, n_max = _as_batch(
        pred_times, gt_times, gt_mask
    )
    max_matches = min(num_queries, n_max)

    matched_pred_indices = np.full((batch_size, max_matches), -1, dtype=np.int32)
    matched_gt_indices = np.full((batch_size, max_matches), -1, dtype=np.int32)
    num_matches = np.zeros(batch_size, dtype=np.int32)
    pred_unmatched_mask = np.ones((batch_size, num_queries), dtype=bool)
    gt_unmatched_mask = np.zeros((batch_size, n_max), dtype=bool)

    for batch_idx in range(batch_size):
        (
            matched_pred_indices[batch_idx],
            matched_gt_indices[batch_idx],
            num_matches[batch_idx],
            pred_unmatched_mask[batch_idx],
            gt_unmatched_mask[batch_idx],
        ) = _assign_single_ordered(
            pred[batch_idx],
            gt[batch_idx],
            mask[batch_idx],
        )

    return MatchResult(
        matched_pred_indices=matched_pred_indices,
        matched_gt_indices=matched_gt_indices,
        num_matches=num_matches,
        pred_unmatched_mask=pred_unmatched_mask,
        gt_unmatched_mask=gt_unmatched_mask,
    )


def assign_onset_pairs_l1_numpy(
    pred_times: np.ndarray,
    gt_times: np.ndarray,
    gt_mask: np.ndarray,
    pred_confidence: np.ndarray | None = None,
) -> MatchResult:
    """Assign prediction slots to GT onsets by minimum total L1 (no tolerance gate).

    Used for training losses so each valid ground-truth onset maps to a unique query
    slot. Inference and metrics still use :func:`match_onsets_numpy` with a time
    tolerance.

    Args:
        pred_times: Predicted onset times in seconds; shape ``(num_queries,)`` or
            ``(batch, num_queries)``.
        gt_times: Ground-truth onset times in seconds; shape ``(n_max_onsets,)`` or
            ``(batch, n_max_onsets)``.
        gt_mask: Mask marking real GT onsets (1) vs padding (0); same shape as
            ``gt_times``.
        pred_confidence: Optional prediction confidences; accepted for API
            compatibility but not used in assignment cost.

    Returns:
        ``MatchResult`` with the same fields as :func:`match_onsets_numpy`.
    """
    _ = pred_confidence
    pred, gt, mask, batch_size, num_queries, n_max = _as_batch(
        pred_times, gt_times, gt_mask
    )
    max_matches = min(num_queries, n_max)

    matched_pred_indices = np.full((batch_size, max_matches), -1, dtype=np.int32)
    matched_gt_indices = np.full((batch_size, max_matches), -1, dtype=np.int32)
    num_matches = np.zeros(batch_size, dtype=np.int32)
    pred_unmatched_mask = np.ones((batch_size, num_queries), dtype=bool)
    gt_unmatched_mask = np.zeros((batch_size, n_max), dtype=bool)

    for batch_idx in range(batch_size):
        (
            matched_pred_indices[batch_idx],
            matched_gt_indices[batch_idx],
            num_matches[batch_idx],
            pred_unmatched_mask[batch_idx],
            gt_unmatched_mask[batch_idx],
        ) = _assign_single_l1(
            pred[batch_idx],
            gt[batch_idx],
            mask[batch_idx],
        )

    return MatchResult(
        matched_pred_indices=matched_pred_indices,
        matched_gt_indices=matched_gt_indices,
        num_matches=num_matches,
        pred_unmatched_mask=pred_unmatched_mask,
        gt_unmatched_mask=gt_unmatched_mask,
    )
