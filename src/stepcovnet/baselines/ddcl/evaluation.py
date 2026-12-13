"""``M-slot48`` binary F1 and decoded timing evaluation for DDCL placement."""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
from torch import nn

from stepcovnet.baselines.ddcl import grounding, timing_diagnostics
from stepcovnet.core import timing_match
from stepcovnet.slot48 import constants, datasets, slots
from stepcovnet.slot48 import eval as slot48_eval
from stepcovnet.slot48 import null_baseline as onset_null_baseline

# Public shared slot48/diagnostic exports.
CORRUPTION_KINDS = slot48_eval.CORRUPTION_KINDS
DEFAULT_THRESHOLDS = slot48_eval.DEFAULT_THRESHOLDS
Slot48Counts = slot48_eval.Slot48Counts
Slot48EvalReport = slot48_eval.Slot48EvalReport
corrupt_chart_audio = slot48_eval.corrupt_chart_audio
counts_at_threshold = slot48_eval.counts_at_threshold
prediction_shift_stats = slot48_eval.prediction_shift_stats
shuffle_slot_null = slot48_eval.shuffle_slot_null

DIAGNOSTIC_CONDITIONS = timing_diagnostics.DIAGNOSTIC_CONDITIONS
DecodedTimingDiagnosticReport = timing_diagnostics.DecodedTimingDiagnosticReport
MaskTimingConditionReport = timing_diagnostics.MaskTimingConditionReport
ThresholdTimingRow = timing_diagnostics.ThresholdTimingRow
diagnose_timing_from_predictions = timing_diagnostics.diagnose_timing_from_predictions
event_counts_at_tolerance = timing_diagnostics.event_counts_at_tolerance
mean_abs_beat_rank_drift = timing_diagnostics.mean_abs_beat_rank_drift
score_binary_masks = timing_diagnostics.score_binary_masks
top_k_mask_flat = timing_diagnostics.top_k_mask_flat
top_k_mask_per_beat = timing_diagnostics.top_k_mask_per_beat

AudioGroundingConditionReport = grounding.AudioGroundingConditionReport
AudioGroundingReport = grounding.AudioGroundingReport
evaluate_audio_grounding = grounding.evaluate_audio_grounding
grounding_report_from_predictions = grounding.grounding_report_from_predictions
predict_chart_slots = grounding.predict_chart_slots

# Non-__all__ compatibility aliases for pre-split private names.
_prediction_shift_stats = prediction_shift_stats
_top_k_mask_flat = top_k_mask_flat
_top_k_mask_per_beat = top_k_mask_per_beat
_mean_abs_beat_rank_drift = mean_abs_beat_rank_drift
_event_counts_at_tolerance = event_counts_at_tolerance
_score_binary_masks = score_binary_masks

SlotPredictor = nn.Module | slot48_eval.SlotPredictor


def evaluate_slot48(
    model: nn.Module | slot48_eval.SlotPredictor,
    charts: list[datasets.DdclChart],
    *,
    seed: int = 42,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
) -> Slot48EvalReport:
    """Predict every val chart and pool ``M-slot48``.

    Args:
        model: PyTorch model or duck-typed :class:`SlotPredictor` stub.
        charts: Loaded beat-grid charts.
        seed: Null-shuffle seed.
        thresholds: Sweep for max-F1.
        device: Optional inference device.
        amp_dtype: Optional autocast dtype.

    Returns:
        Pooled :class:`Slot48EvalReport`.

    Raises:
        ValueError: If ``charts`` is empty.
    """
    if not charts:
        raise ValueError("charts must be non-empty")
    pred_parts = [
        predict_chart_slots(model, chart, device=device, amp_dtype=amp_dtype)
        for chart in charts
    ]
    tgt_parts = [chart.slots for chart in charts]
    return slot48_eval.score_slot48_predictions(
        pred_parts,
        tgt_parts,
        seed=seed,
        threshold_primary=constants.THRESHOLD_05,
        thresholds=thresholds,
        citation="omalley2025ddcl",
        published_f1_at_05=constants.PUBLISHED_F1_AT_05_EXPANDED,
        published_f1_max=constants.PUBLISHED_F1_MAX_EXPANDED,
    )


def report_as_dict(report: Slot48EvalReport, *, weights: str) -> dict[str, object]:
    """Serialize a DDCL report with Table 2 citations.

    Args:
        report: Pooled ``M-slot48`` scores.
        weights: Checkpoint tag.

    Returns:
        JSON-serializable mapping.
    """
    return slot48_eval.report_as_dict(
        report,
        weights=weights,
        citation="omalley2025ddcl",
        published_f1_at_05=constants.PUBLISHED_F1_AT_05_EXPANDED,
        published_f1_max=constants.PUBLISHED_F1_MAX_EXPANDED,
    )


@dataclasses.dataclass(frozen=True)
class DecodedTimingReport:
    """Ordered ``timing_match`` of slot-center times. Not ``M-slot48`` F1.

    Attributes:
        micro_timing_match: ``n_matched / max(n_pred, n_ref)``.
        tolerance_sec: Match window in seconds.
        threshold: Occupancy cutoff used to decode slots.
        n_matched: Ordered pairs inside the window.
        n_pred: Decoded onset count.
        n_ref: Chart onset count.
        n_charts: Charts pooled.
    """

    micro_timing_match: float
    tolerance_sec: float
    threshold: float
    n_matched: int
    n_pred: int
    n_ref: int
    n_charts: int

    def as_dict(self) -> dict[str, float | int | str]:
        """Serialize for JSON.

        Returns:
            JSON-serializable mapping.
        """
        return {
            "metric": "timing_match",
            "tolerance_sec": self.tolerance_sec,
            "threshold": self.threshold,
            "micro_timing_match": self.micro_timing_match,
            "n_matched": self.n_matched,
            "n_pred": self.n_pred,
            "n_ref": self.n_ref,
            "n_charts": self.n_charts,
        }


def timing_match_from_predictions(
    charts: list[datasets.DdclChart],
    predictions: list[np.ndarray],
    *,
    threshold: float = constants.THRESHOLD_05,
    tolerance_sec: float = timing_match.DEFAULT_TOLERANCE_SEC,
) -> DecodedTimingReport:
    """Score slot-center times against chart onset times.

    Args:
        charts: Charts with BPM segments and ``gt_times_sec``.
        predictions: Slot probabilities aligned with ``charts``.
        threshold: Occupancy cutoff for decoding.
        tolerance_sec: Ordered-match window.

    Returns:
        Micro ``timing_match`` and pooled counts. This is not ``M-slot48`` F1.

    Raises:
        ValueError: If ``charts`` is empty, lengths differ, or BPM is missing.
    """
    if not charts:
        raise ValueError("charts must be non-empty")
    if len(predictions) != len(charts):
        raise ValueError("predictions must align with charts")
    total_matched = 0
    total_pred = 0
    total_ref = 0
    for chart, pred in zip(charts, predictions, strict=True):
        timing = chart.effective_timing_segments
        if not timing:
            raise ValueError(f"missing BPM segments for {chart.song_key}")
        decoded = slots.occupied_center_times(
            pred,
            chart.offset_sec,
            timing,
            threshold=threshold,
        )
        ref = np.asarray(chart.gt_times_sec, dtype=np.float64).reshape(-1)
        n_matched, n_ref = timing_match.timing_match_counts_numpy(
            decoded,
            ref,
            tolerance_sec=tolerance_sec,
        )
        total_matched += n_matched
        total_pred += int(decoded.size)
        total_ref += n_ref
    denom = timing_match.timing_match_denom(total_pred, total_ref)
    micro = float(total_matched) / float(denom) if denom else 0.0
    return DecodedTimingReport(
        micro_timing_match=micro,
        tolerance_sec=float(tolerance_sec),
        threshold=float(threshold),
        n_matched=total_matched,
        n_pred=total_pred,
        n_ref=total_ref,
        n_charts=len(charts),
    )


def evaluate_decoded_timing(
    model: SlotPredictor,
    charts: list[datasets.DdclChart],
    *,
    threshold: float = constants.THRESHOLD_05,
    tolerance_sec: float = timing_match.DEFAULT_TOLERANCE_SEC,
) -> DecodedTimingReport:
    """Predict slots and score decoded times with ``timing_match``.

    Args:
        model: PyTorch model with DDCL placement inputs.
        charts: Loaded beat-grid charts with BPM and onset times.
        threshold: Occupancy cutoff for decoding.
        tolerance_sec: Ordered-match window.

    Returns:
        Micro ``timing_match`` report.
    """
    predictions = [predict_chart_slots(model, chart) for chart in charts]
    return timing_match_from_predictions(
        charts,
        predictions,
        threshold=threshold,
        tolerance_sec=tolerance_sec,
    )


def diagnose_decoded_timing(
    model: SlotPredictor,
    charts: list[datasets.DdclChart],
    *,
    threshold: float = constants.THRESHOLD_05,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    tolerance_sec: float = timing_match.DEFAULT_TOLERANCE_SEC,
    seed: int = onset_null_baseline.DEFAULT_SEED,
) -> DecodedTimingDiagnosticReport:
    """Predict chart slots once and run counterfactual timing diagnostics.

    Args:
        model: PyTorch model with DDCL placement inputs.
        charts: Loaded beat-grid charts with BPM and onset times.
        threshold: Primary occupancy cutoff for ``raw``, ``fp_removed``, ``fn_filled``.
        thresholds: Occupancy cutoffs for the threshold sweep.
        tolerance_sec: Match window in seconds.
        seed: Base RNG seed for audio-blind null baselines.

    Returns:
        Counterfactual mask and threshold diagnostic report.
    """
    predictions = [predict_chart_slots(model, chart) for chart in charts]
    return timing_diagnostics.diagnose_timing_from_predictions(
        charts,
        predictions,
        threshold=threshold,
        thresholds=thresholds,
        tolerance_sec=tolerance_sec,
        seed=seed,
    )


__all__ = [
    "AudioGroundingConditionReport",
    "AudioGroundingReport",
    "CORRUPTION_KINDS",
    "DIAGNOSTIC_CONDITIONS",
    "DEFAULT_THRESHOLDS",
    "DecodedTimingDiagnosticReport",
    "DecodedTimingReport",
    "MaskTimingConditionReport",
    "Slot48Counts",
    "Slot48EvalReport",
    "SlotPredictor",
    "ThresholdTimingRow",
    "corrupt_chart_audio",
    "counts_at_threshold",
    "diagnose_decoded_timing",
    "diagnose_timing_from_predictions",
    "evaluate_audio_grounding",
    "evaluate_decoded_timing",
    "evaluate_slot48",
    "event_counts_at_tolerance",
    "grounding_report_from_predictions",
    "mean_abs_beat_rank_drift",
    "predict_chart_slots",
    "prediction_shift_stats",
    "report_as_dict",
    "score_binary_masks",
    "shuffle_slot_null",
    "timing_match_from_predictions",
    "top_k_mask_flat",
    "top_k_mask_per_beat",
]
