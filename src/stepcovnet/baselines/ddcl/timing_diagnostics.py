"""Timing-error and threshold-sweep diagnostics for decoded DDCL predictions."""

from __future__ import annotations

import dataclasses

import numpy as np

from stepcovnet.core import peak_pick, timing_match
from stepcovnet.onset_events import metrics
from stepcovnet.slot48 import constants, datasets, slots
from stepcovnet.slot48 import eval as slot48_eval
from stepcovnet.slot48 import null_baseline as onset_null_baseline

DEFAULT_THRESHOLDS = slot48_eval.DEFAULT_THRESHOLDS
Slot48Counts = slot48_eval.Slot48Counts
counts_at_threshold = slot48_eval.counts_at_threshold

DIAGNOSTIC_CONDITIONS = (
    "oracle",
    "raw",
    "fp_removed",
    "fn_filled",
    "chart_top_k",
    "beat_top_k",
)


def top_k_mask_flat(scores: np.ndarray, count: int) -> np.ndarray:
    """Select the ``count`` highest-probability cells across a chart grid.

    Args:
        scores: Slot probability matrix ``(n_beats, n_slots)``.
        count: Number of occupied cells to select.

    Returns:
        Binary float64 grid of shape ``scores.shape``.
    """
    grid = np.asarray(scores, dtype=np.float64)
    out = np.zeros_like(grid, dtype=np.float64)
    k = min(max(int(count), 0), int(grid.size))
    if k <= 0:
        return out
    flat = grid.reshape(-1)
    top_indices = np.argsort(-flat, kind="stable")[:k]
    out.reshape(-1)[top_indices] = 1.0
    return out


def top_k_mask_per_beat(scores: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Select the oracle count of highest-probability slots within each beat.

    Args:
        scores: Slot probability matrix ``(n_beats, n_slots)``.
        target: Ground-truth binary matrix ``(n_beats, n_slots)``.

    Returns:
        Binary float64 grid matching each beat's ground-truth slot count.
    """
    grid = np.asarray(scores, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64) >= 0.5
    out = np.zeros_like(grid, dtype=np.float64)
    for beat_idx in range(grid.shape[0]):
        k = int(tgt[beat_idx].sum())
        if k <= 0:
            continue
        row = grid[beat_idx]
        top_indices = np.argsort(-row, kind="stable")[: min(k, row.size)]
        out[beat_idx, top_indices] = 1.0
    return out


def mean_abs_beat_rank_drift(pred_bin: np.ndarray, tgt_bin: np.ndarray) -> float:
    """Compute mean absolute cumulative count error across beats of one chart.

    Args:
        pred_bin: Predicted binary grid ``(n_beats, n_slots)``.
        tgt_bin: Ground-truth binary grid ``(n_beats, n_slots)``.

    Returns:
        Mean ``|cumsum(pred_per_beat - gt_per_beat)|`` over beats.
    """
    if pred_bin.shape[0] == 0:
        return 0.0
    diff_per_beat = pred_bin.astype(np.int64).sum(axis=1) - tgt_bin.astype(
        np.int64
    ).sum(axis=1)
    cum_drift = np.cumsum(diff_per_beat)
    return float(np.mean(np.abs(cum_drift)))


def event_counts_at_tolerance(
    pred_times: np.ndarray,
    ref_times: np.ndarray,
    *,
    tolerance_sec: float,
) -> tuple[int, int, int]:
    """Count bipartite onset matches within ``tolerance_sec`` for one chart.

    Args:
        pred_times: Sorted predicted onset times in seconds.
        ref_times: Sorted reference onset times in seconds.
        tolerance_sec: Match window in seconds.

    Returns:
        Tuple ``(true_positives, false_positives, false_negatives)``.
    """
    pred = np.asarray(pred_times, dtype=np.float64).reshape(-1)
    ref = np.asarray(ref_times, dtype=np.float64).reshape(-1)
    if pred.size == 0 or ref.size == 0:
        return 0, int(pred.size), int(ref.size)
    tp, fp, fn = metrics.count_event_onset_errors_numpy(
        pred,
        np.ones_like(pred),
        ref,
        np.ones_like(ref),
        tolerance_sec,
        0.5,
        0.0,
    )
    return int(tp), int(fp), int(fn)


@dataclasses.dataclass(frozen=True)
class MaskTimingConditionReport:
    """Pooled slot, rank-ordered, and bipartite timing metrics for one mask mode.

    Attributes:
        condition: Mask condition name from :data:`DIAGNOSTIC_CONDITIONS`.
        slot_f1: Micro ``M-slot48`` F1 for this binary mask.
        slot_tp: Pooled slot true positives.
        slot_fp: Pooled slot false positives.
        slot_fn: Pooled slot false negatives.
        micro_timing_match: Rank-indexed ``n_matched / max(n_pred, n_ref)``.
        timing_n_matched: Ordered pairs within ``tolerance_sec``.
        n_pred: Pooled decoded onset count.
        n_ref: Pooled ground-truth onset count.
        null_timing_match: Strongest audio-blind ``timing_match`` floor.
        null_timing_kind: Baseline kind achieving ``null_timing_match``.
        skill_timing_match: Normalized headroom skill over ``null_timing_match``.
        micro_event_f1: Bipartite Hungarian event F1 within ``tolerance_sec``.
        event_tp: Pooled bipartite true positives.
        event_fp: Pooled bipartite false positives.
        event_fn: Pooled bipartite false negatives.
        null_event_f1: Strongest audio-blind bipartite event-F1 floor.
        null_event_kind: Baseline kind achieving ``null_event_f1``.
        skill_event_f1: Normalized headroom skill over ``null_event_f1``.
        charts_exact_count: Charts where ``n_pred == n_ref``.
        mean_abs_beat_rank_drift: Mean across charts of per-beat ``|cumsum(FP - FN)|``.
    """

    condition: str
    slot_f1: float
    slot_tp: int
    slot_fp: int
    slot_fn: int
    micro_timing_match: float
    timing_n_matched: int
    n_pred: int
    n_ref: int
    null_timing_match: float
    null_timing_kind: str
    skill_timing_match: float
    micro_event_f1: float
    event_tp: int
    event_fp: int
    event_fn: int
    null_event_f1: float
    null_event_kind: str
    skill_event_f1: float
    charts_exact_count: int
    mean_abs_beat_rank_drift: float

    def as_dict(self) -> dict[str, float | int | str]:
        """Serialize condition metrics for JSON.

        Returns:
            JSON-serializable mapping.
        """
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class ThresholdTimingRow:
    """Pooled slot, ordered-timing, and bipartite metrics at one cutoff.

    Attributes:
        threshold: Occupancy cutoff applied to slot probabilities.
        slot_f1: Micro ``M-slot48`` F1 at ``threshold``.
        micro_timing_match: Rank-indexed ``timing_match`` at ``threshold``.
        micro_event_f1: Bipartite Hungarian event F1 at ``threshold``.
        timing_n_matched: Ordered pairs within ``tolerance_sec``.
        n_pred: Pooled decoded onset count.
        n_ref: Pooled ground-truth onset count.
        charts_exact_count: Charts where ``n_pred == n_ref``.
        mean_abs_beat_rank_drift: Mean across charts of per-beat ``|cumsum(FP - FN)|``.
    """

    threshold: float
    slot_f1: float
    micro_timing_match: float
    micro_event_f1: float
    timing_n_matched: int
    n_pred: int
    n_ref: int
    charts_exact_count: int
    mean_abs_beat_rank_drift: float

    def as_dict(self) -> dict[str, float | int]:
        """Serialize threshold row for JSON.

        Returns:
            JSON-serializable mapping.
        """
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class DecodedTimingDiagnosticReport:
    """Counterfactual mask ablations and threshold sweep for decoded slot timing.

    Attributes:
        threshold: Primary occupancy cutoff for ``raw``, ``fp_removed``, ``fn_filled``.
        tolerance_sec: Time match tolerance in seconds.
        n_charts: Charts evaluated.
        n_beats: Pooled integer beats across ``n_charts``.
        conditions: Mapping from condition name to its pooled report.
        threshold_sweep: Sweep rows across occupancy cutoffs.
    """

    threshold: float
    tolerance_sec: float
    n_charts: int
    n_beats: int
    conditions: dict[str, MaskTimingConditionReport]
    threshold_sweep: tuple[ThresholdTimingRow, ...]

    def as_dict(self) -> dict[str, object]:
        """Serialize full diagnostic report for JSON.

        Returns:
            JSON-serializable mapping.
        """
        return {
            "metric": "timing_match_diagnostic",
            "threshold": self.threshold,
            "tolerance_sec": self.tolerance_sec,
            "n_charts": self.n_charts,
            "n_beats": self.n_beats,
            "conditions": {
                name: cond.as_dict() for name, cond in self.conditions.items()
            },
            "threshold_sweep": [row.as_dict() for row in self.threshold_sweep],
        }


def score_binary_masks(
    condition: str,
    charts: list[datasets.DdclChart],
    masks: list[np.ndarray],
    *,
    tolerance_sec: float,
    seed: int,
) -> MaskTimingConditionReport:
    """Pool slot, ordered-timing, bipartite, and null metrics for binary masks.

    Args:
        condition: Condition label.
        charts: Loaded charts with BPM segments and ``gt_times_sec``.
        masks: Binary ``(n_beats, 48)`` grids aligned with ``charts``.
        tolerance_sec: Match tolerance in seconds.
        seed: Base RNG seed for audio-blind null baselines.

    Returns:
        Pooled condition report.
    """
    slot_tp = 0
    slot_fp = 0
    slot_fn = 0
    timing_matched = 0
    total_pred = 0
    total_ref = 0
    event_tp = 0
    event_fp = 0
    event_fn = 0
    exact_count = 0
    drifts: list[float] = []
    null_rows: list[list[onset_null_baseline.NullCounts]] = []

    for chart_idx, (chart, mask) in enumerate(zip(charts, masks, strict=True)):
        pred_bin = np.asarray(mask, dtype=np.float64) >= 0.5
        tgt_bin = np.asarray(chart.slots, dtype=np.float64) >= 0.5
        counts = counts_at_threshold(pred_bin.astype(np.float64), chart.slots, 0.5)
        slot_tp += counts.true_positives
        slot_fp += counts.false_positives
        slot_fn += counts.false_negatives
        drifts.append(mean_abs_beat_rank_drift(pred_bin, tgt_bin))

        timing = chart.effective_timing_segments
        decoded = slots.occupied_center_times(
            pred_bin.astype(np.float64),
            chart.offset_sec,
            timing,
            threshold=0.5,
        )
        ref = np.asarray(chart.gt_times_sec, dtype=np.float64).reshape(-1)
        n_matched, n_ref = timing_match.timing_match_counts_numpy(
            decoded,
            ref,
            tolerance_sec=tolerance_sec,
        )
        n_pred = int(decoded.size)
        if n_pred == n_ref:
            exact_count += 1
        timing_matched += n_matched
        total_pred += n_pred
        total_ref += n_ref

        c_tp, c_fp, c_fn = event_counts_at_tolerance(
            decoded,
            ref,
            tolerance_sec=tolerance_sec,
        )
        event_tp += c_tp
        event_fp += c_fp
        event_fn += c_fn

        end_sec = float(
            slots.beat_to_time_sec(
                float(chart.slots.shape[0]),
                chart.offset_sec,
                timing,
            )
        )
        duration_sec = max(end_sec, float(ref.max()) if ref.size else 0.0)
        null_rows.append(
            onset_null_baseline.null_counts_for_song(
                ref,
                duration_sec=duration_sec,
                n_pred=n_pred,
                tolerance_sec=tolerance_sec,
                seed=seed + chart_idx,
            )
        )

    slot_f1 = Slot48Counts(slot_tp, slot_fp, slot_fn).f_score
    denom = timing_match.timing_match_denom(total_pred, total_ref)
    micro_timing = float(timing_matched) / float(denom) if denom else 0.0
    micro_event = peak_pick.OnsetMatchCounts(event_tp, event_fp, event_fn).f_score
    aggregated_nulls = onset_null_baseline.aggregate_null_counts(null_rows)
    null_event_kind, null_event_val = onset_null_baseline.strongest_null(
        aggregated_nulls,
        metric="event_f1",
    )
    null_timing_kind, null_timing_val = onset_null_baseline.strongest_null(
        aggregated_nulls,
        metric="timing_match",
    )
    return MaskTimingConditionReport(
        condition=condition,
        slot_f1=slot_f1,
        slot_tp=slot_tp,
        slot_fp=slot_fp,
        slot_fn=slot_fn,
        micro_timing_match=micro_timing,
        timing_n_matched=timing_matched,
        n_pred=total_pred,
        n_ref=total_ref,
        null_timing_match=null_timing_val,
        null_timing_kind=null_timing_kind,
        skill_timing_match=onset_null_baseline.skill_over_null(
            micro_timing,
            null_timing_val,
        ),
        micro_event_f1=micro_event,
        event_tp=event_tp,
        event_fp=event_fp,
        event_fn=event_fn,
        null_event_f1=null_event_val,
        null_event_kind=null_event_kind,
        skill_event_f1=onset_null_baseline.skill_over_null(
            micro_event,
            null_event_val,
        ),
        charts_exact_count=exact_count,
        mean_abs_beat_rank_drift=float(np.mean(drifts)) if drifts else 0.0,
    )


def diagnose_timing_from_predictions(
    charts: list[datasets.DdclChart],
    predictions: list[np.ndarray],
    *,
    threshold: float = constants.THRESHOLD_05,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    tolerance_sec: float = timing_match.DEFAULT_TOLERANCE_SEC,
    seed: int = onset_null_baseline.DEFAULT_SEED,
) -> DecodedTimingDiagnosticReport:
    """Measure how false slots and missed slots affect decoded ``timing_match``.

    Evaluates six counterfactual binary masks on the same predicted probabilities
    (``oracle``, ``raw``, ``fp_removed``, ``fn_filled``, ``chart_top_k``,
    ``beat_top_k``) plus a threshold sweep, reporting both rank-indexed
    ``timing_match`` and order-invariant bipartite event F1 within ``tolerance_sec``.

    Args:
        charts: Loaded charts with BPM segments and ``gt_times_sec``.
        predictions: Predicted ``(n_beats, 48)`` slot probabilities per chart.
        threshold: Primary occupancy cutoff for ``raw``, ``fp_removed``, ``fn_filled``.
        thresholds: Occupancy cutoffs for the threshold sweep.
        tolerance_sec: Match window in seconds.
        seed: Base RNG seed for audio-blind null baselines.

    Returns:
        Counterfactual mask and threshold diagnostic report.

    Raises:
        ValueError: If ``charts`` is empty, lengths differ, or BPM is missing.
    """
    if not charts:
        raise ValueError("charts must be non-empty")
    if len(predictions) != len(charts):
        raise ValueError("predictions must align with charts")
    for chart in charts:
        if not chart.effective_timing_segments:
            raise ValueError(f"missing BPM segments for {chart.song_key}")

    oracle_masks: list[np.ndarray] = []
    raw_masks: list[np.ndarray] = []
    fp_removed_masks: list[np.ndarray] = []
    fn_filled_masks: list[np.ndarray] = []
    chart_top_k_masks: list[np.ndarray] = []
    beat_top_k_masks: list[np.ndarray] = []

    for chart, pred in zip(charts, predictions, strict=True):
        tgt_bin = np.asarray(chart.slots, dtype=np.float64) >= 0.5
        pred_probs = np.asarray(pred, dtype=np.float64)
        pred_bin = pred_probs >= float(threshold)
        oracle_masks.append(tgt_bin.astype(np.float64))
        raw_masks.append(pred_bin.astype(np.float64))
        fp_removed_masks.append(np.logical_and(pred_bin, tgt_bin).astype(np.float64))
        fn_filled_masks.append(np.logical_or(pred_bin, tgt_bin).astype(np.float64))
        chart_top_k_masks.append(top_k_mask_flat(pred_probs, int(tgt_bin.sum())))
        beat_top_k_masks.append(top_k_mask_per_beat(pred_probs, chart.slots))

    condition_masks = {
        "oracle": oracle_masks,
        "raw": raw_masks,
        "fp_removed": fp_removed_masks,
        "fn_filled": fn_filled_masks,
        "chart_top_k": chart_top_k_masks,
        "beat_top_k": beat_top_k_masks,
    }
    conditions = {
        name: score_binary_masks(
            name,
            charts,
            masks,
            tolerance_sec=tolerance_sec,
            seed=seed,
        )
        for name, masks in condition_masks.items()
    }

    sweep_rows: list[ThresholdTimingRow] = []
    for tau in thresholds:
        slot_tp = 0
        slot_fp = 0
        slot_fn = 0
        timing_matched = 0
        total_pred = 0
        total_ref = 0
        event_tp = 0
        event_fp = 0
        event_fn = 0
        exact_count = 0
        drifts: list[float] = []
        for chart, pred in zip(charts, predictions, strict=True):
            pred_bin = np.asarray(pred, dtype=np.float64) >= float(tau)
            tgt_bin = np.asarray(chart.slots, dtype=np.float64) >= 0.5
            c_slot = counts_at_threshold(pred, chart.slots, float(tau))
            slot_tp += c_slot.true_positives
            slot_fp += c_slot.false_positives
            slot_fn += c_slot.false_negatives
            drifts.append(mean_abs_beat_rank_drift(pred_bin, tgt_bin))
            decoded = slots.occupied_center_times(
                pred,
                chart.offset_sec,
                chart.effective_timing_segments,
                threshold=float(tau),
            )
            ref = np.asarray(chart.gt_times_sec, dtype=np.float64).reshape(-1)
            n_matched, n_ref = timing_match.timing_match_counts_numpy(
                decoded,
                ref,
                tolerance_sec=tolerance_sec,
            )
            n_pred = int(decoded.size)
            if n_pred == n_ref:
                exact_count += 1
            timing_matched += n_matched
            total_pred += n_pred
            total_ref += n_ref
            c_tp, c_fp, c_fn = event_counts_at_tolerance(
                decoded,
                ref,
                tolerance_sec=tolerance_sec,
            )
            event_tp += c_tp
            event_fp += c_fp
            event_fn += c_fn
        denom = timing_match.timing_match_denom(total_pred, total_ref)
        sweep_rows.append(
            ThresholdTimingRow(
                threshold=float(tau),
                slot_f1=Slot48Counts(slot_tp, slot_fp, slot_fn).f_score,
                micro_timing_match=(
                    float(timing_matched) / float(denom) if denom else 0.0
                ),
                micro_event_f1=peak_pick.OnsetMatchCounts(
                    event_tp, event_fp, event_fn
                ).f_score,
                timing_n_matched=timing_matched,
                n_pred=total_pred,
                n_ref=total_ref,
                charts_exact_count=exact_count,
                mean_abs_beat_rank_drift=float(np.mean(drifts)) if drifts else 0.0,
            )
        )

    n_beats = sum(int(chart.slots.shape[0]) for chart in charts)
    return DecodedTimingDiagnosticReport(
        threshold=float(threshold),
        tolerance_sec=float(tolerance_sec),
        n_charts=len(charts),
        n_beats=n_beats,
        conditions=conditions,
        threshold_sweep=tuple(sweep_rows),
    )


__all__ = [
    "DIAGNOSTIC_CONDITIONS",
    "DecodedTimingDiagnosticReport",
    "MaskTimingConditionReport",
    "ThresholdTimingRow",
    "diagnose_timing_from_predictions",
    "event_counts_at_tolerance",
    "mean_abs_beat_rank_drift",
    "score_binary_masks",
    "top_k_mask_flat",
    "top_k_mask_per_beat",
]
