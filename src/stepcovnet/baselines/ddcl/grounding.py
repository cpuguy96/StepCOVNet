"""DDCL slot predictor runner and audio-grounding diagnostics."""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.baselines.ddcl import timing_diagnostics
from stepcovnet.core import timing_match
from stepcovnet.slot48 import constants, datasets
from stepcovnet.slot48 import eval as slot48_eval
from stepcovnet.slot48 import null_baseline as onset_null_baseline
from stepcovnet.slot48 import placement_common as pc

CORRUPTION_KINDS = slot48_eval.CORRUPTION_KINDS
DEFAULT_THRESHOLDS = slot48_eval.DEFAULT_THRESHOLDS
corrupt_chart_audio = slot48_eval.corrupt_chart_audio
counts_at_threshold = slot48_eval.counts_at_threshold
shuffle_slot_null = slot48_eval.shuffle_slot_null
SlotPredictor = nn.Module | slot48_eval.SlotPredictor


def predict_chart_slots(
    model: nn.Module | slot48_eval.SlotPredictor,
    chart: datasets.DdclChart,
    *,
    batch_size: int = constants.PREDICT_BEAT_BATCH,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    """Return slot probabilities for one chart in beat chunks.

    Args:
        model: Trained PyTorch placement model or duck-typed predictor stub.
        chart: Loaded beat-grid chart.
        batch_size: Beats per forward chunk for ``nn.Module`` inference.
        device: Optional inference device (defaults to model device or CPU).
        amp_dtype: Optional autocast dtype (default fp32).

    Returns:
        Probabilities ``(n_beats, 48)``.
    """
    parts: list[np.ndarray] = []
    if isinstance(model, nn.Module):
        target_device = pc.resolve_model_device(model, device)
        was_training = model.training
        model.eval()
        step = max(1, int(batch_size))
        try:
            with torch.no_grad():
                for start in range(0, chart.n_beats, step):
                    indices = np.arange(
                        start, min(chart.n_beats, start + step), dtype=np.int64
                    )
                    inputs_np = datasets.windows_for_indices(chart, indices)
                    inputs_t = {
                        k: torch.as_tensor(v, dtype=torch.float32, device=target_device)
                        for k, v in inputs_np.items()
                    }
                    with runtime.autocast_context(target_device, amp_dtype):
                        probs = model(inputs_t)
                    pred = probs.detach().float().cpu().numpy()
                    if pred.ndim == 1:
                        pred = pred.reshape(1, -1)
                    parts.append(pred)
        finally:
            if was_training:
                model.train()
    else:
        for beat_idxs in datasets.iter_window_batches(chart):
            inputs = datasets.windows_for_indices(chart, beat_idxs)
            pred = np.asarray(model.predict(inputs, verbose=0), dtype=np.float32)
            if pred.ndim == 1:
                pred = pred.reshape(1, -1)
            parts.append(pred)
    return np.concatenate(parts, axis=0)


@dataclasses.dataclass(frozen=True)
class AudioGroundingConditionReport:
    """Slot, decoded ±20 ms, and prediction-shift metrics for one corruption mode.

    Attributes:
        corruption: Corruption kind from :data:`CORRUPTION_KINDS`.
        slot_f1_at_05: Micro ``M-slot48`` F1 at ``threshold``.
        slot_f1_max: Best micro ``M-slot48`` F1 over the threshold sweep.
        slot_best_threshold: Threshold achieving ``slot_f1_max``.
        slot_null_f1_at_05: Beat-shuffled GT ``M-slot48`` F1 at ``threshold``.
        slot_skill_f1_at_05: Raw ``slot_f1_at_05 - slot_null_f1_at_05``.
        slot_tp: Pooled slot true positives at ``threshold``.
        slot_fp: Pooled slot false positives at ``threshold``.
        slot_fn: Pooled slot false negatives at ``threshold``.
        micro_event_f1: Bipartite Hungarian ±20 ms event F1 of decoded slot centers.
        null_event_f1: Strongest audio-blind bipartite event-F1 floor.
        null_event_kind: Baseline kind achieving ``null_event_f1``.
        skill_event_f1: Headroom-normalized skill over ``null_event_f1``.
        micro_timing_match: Rank-indexed ``timing_match`` of decoded slot centers.
        n_pred: Pooled decoded onset count at ``threshold``.
        n_ref: Pooled ground-truth onset count.
        mean_abs_prob_delta: Mean ``|p_corrupt - p_none|`` across all beat slots.
        slot_flip_rate: Fraction of binary slot decisions changed vs ``none``.
        occupied_jaccard_distance: ``1 - IoU`` of occupied slots vs ``none``.
    """

    corruption: str
    slot_f1_at_05: float
    slot_f1_max: float
    slot_best_threshold: float
    slot_null_f1_at_05: float
    slot_skill_f1_at_05: float
    slot_tp: int
    slot_fp: int
    slot_fn: int
    micro_event_f1: float
    null_event_f1: float
    null_event_kind: str
    skill_event_f1: float
    micro_timing_match: float
    n_pred: int
    n_ref: int
    mean_abs_prob_delta: float
    slot_flip_rate: float
    occupied_jaccard_distance: float

    def as_dict(self) -> dict[str, float | int | str]:
        """Serialize grounding condition metrics for JSON.

        Returns:
            JSON-serializable mapping.
        """
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class AudioGroundingReport:
    """Audio-corruption grounding report across ``none``, ``shuffle``, ``zeros``.

    Attributes:
        threshold: Occupancy cutoff applied to slot probabilities.
        tolerance_sec: Time match window in seconds.
        n_charts: Charts evaluated.
        n_beats: Pooled integer beats across ``n_charts``.
        conditions: Mapping from corruption kind to its condition report.
        slot_f1_drop_shuffle: ``none.slot_f1_at_05 - shuffle.slot_f1_at_05``.
        slot_f1_drop_zeros: ``none.slot_f1_at_05 - zeros.slot_f1_at_05``.
        event_skill_drop_shuffle: ``none.skill_event_f1 - shuffle.skill_event_f1``.
        event_skill_drop_zeros: ``none.skill_event_f1 - zeros.skill_event_f1``.
    """

    threshold: float
    tolerance_sec: float
    n_charts: int
    n_beats: int
    conditions: dict[str, AudioGroundingConditionReport]
    slot_f1_drop_shuffle: float
    slot_f1_drop_zeros: float
    event_skill_drop_shuffle: float
    event_skill_drop_zeros: float

    def as_dict(self) -> dict[str, object]:
        """Serialize full audio-grounding report for JSON.

        Returns:
            JSON-serializable mapping.
        """
        return {
            "metric": "audio_grounding_ablation",
            "threshold": self.threshold,
            "tolerance_sec": self.tolerance_sec,
            "n_charts": self.n_charts,
            "n_beats": self.n_beats,
            "slot_f1_drop_shuffle": self.slot_f1_drop_shuffle,
            "slot_f1_drop_zeros": self.slot_f1_drop_zeros,
            "event_skill_drop_shuffle": self.event_skill_drop_shuffle,
            "event_skill_drop_zeros": self.event_skill_drop_zeros,
            "conditions": {
                name: cond.as_dict() for name, cond in self.conditions.items()
            },
        }


def grounding_report_from_predictions(
    charts: list[datasets.DdclChart],
    predictions_by_corruption: dict[str, list[np.ndarray]],
    *,
    threshold: float = constants.THRESHOLD_05,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    tolerance_sec: float = timing_match.DEFAULT_TOLERANCE_SEC,
    seed: int = onset_null_baseline.DEFAULT_SEED,
) -> AudioGroundingReport:
    """Score precomputed ``none`` / ``shuffle`` / ``zeros`` slot predictions.

    Args:
        charts: Loaded charts with BPM segments and ``gt_times_sec``.
        predictions_by_corruption: Mapping from each kind in :data:`CORRUPTION_KINDS`
            to per-chart ``(n_beats, 48)`` predicted probabilities.
        threshold: Occupancy cutoff for slot F1, decoded timing, and flip rates.
        thresholds: Sweep for ``slot_f1_max``.
        tolerance_sec: Match window in seconds.
        seed: Base RNG seed for beat-shuffle and audio-blind null baselines.

    Returns:
        Audio-grounding ablation report.

    Raises:
        ValueError: If ``charts`` is empty, BPM is missing, or predictions are missing.
    """
    if not charts:
        raise ValueError("charts must be non-empty")
    for chart in charts:
        if not chart.effective_timing_segments:
            raise ValueError(f"missing BPM segments for {chart.song_key}")
    for kind in CORRUPTION_KINDS:
        preds = predictions_by_corruption.get(kind)
        if preds is None or len(preds) != len(charts):
            raise ValueError(
                f"predictions_by_corruption[{kind!r}] must align with charts"
            )

    tgt_all = np.concatenate([chart.slots for chart in charts], axis=0)
    rng = np.random.default_rng(seed)
    null_pred = shuffle_slot_null(tgt_all, rng)
    slot_null_f1 = counts_at_threshold(null_pred, tgt_all, float(threshold)).f_score

    baseline_preds = predictions_by_corruption["none"]
    conditions: dict[str, AudioGroundingConditionReport] = {}
    for kind in CORRUPTION_KINDS:
        preds = predictions_by_corruption[kind]
        pred_all = np.concatenate(preds, axis=0)
        counts_primary, best_f1, best_threshold = slot48_eval.sweep_slot_counts(
            pred_all,
            tgt_all,
            threshold=float(threshold),
            thresholds=thresholds,
        )

        masks = [
            (np.asarray(pred, dtype=np.float64) >= float(threshold)).astype(np.float64)
            for pred in preds
        ]
        timing_cond = timing_diagnostics.score_binary_masks(
            kind,
            charts,
            masks,
            tolerance_sec=tolerance_sec,
            seed=seed,
        )
        mean_abs_delta, flip_rate, jaccard_dist = slot48_eval.prediction_shift_stats(
            baseline_preds,
            preds,
            threshold=threshold,
        )
        conditions[kind] = AudioGroundingConditionReport(
            corruption=kind,
            slot_f1_at_05=counts_primary.f_score,
            slot_f1_max=best_f1,
            slot_best_threshold=best_threshold,
            slot_null_f1_at_05=slot_null_f1,
            slot_skill_f1_at_05=counts_primary.f_score - slot_null_f1,
            slot_tp=counts_primary.true_positives,
            slot_fp=counts_primary.false_positives,
            slot_fn=counts_primary.false_negatives,
            micro_event_f1=timing_cond.micro_event_f1,
            null_event_f1=timing_cond.null_event_f1,
            null_event_kind=timing_cond.null_event_kind,
            skill_event_f1=timing_cond.skill_event_f1,
            micro_timing_match=timing_cond.micro_timing_match,
            n_pred=timing_cond.n_pred,
            n_ref=timing_cond.n_ref,
            mean_abs_prob_delta=mean_abs_delta,
            slot_flip_rate=flip_rate,
            occupied_jaccard_distance=jaccard_dist,
        )

    none_cond = conditions["none"]
    shuffle_cond = conditions["shuffle"]
    zeros_cond = conditions["zeros"]
    n_beats = int(tgt_all.shape[0])
    return AudioGroundingReport(
        threshold=float(threshold),
        tolerance_sec=float(tolerance_sec),
        n_charts=len(charts),
        n_beats=n_beats,
        conditions=conditions,
        slot_f1_drop_shuffle=none_cond.slot_f1_at_05 - shuffle_cond.slot_f1_at_05,
        slot_f1_drop_zeros=none_cond.slot_f1_at_05 - zeros_cond.slot_f1_at_05,
        event_skill_drop_shuffle=(
            none_cond.skill_event_f1 - shuffle_cond.skill_event_f1
        ),
        event_skill_drop_zeros=none_cond.skill_event_f1 - zeros_cond.skill_event_f1,
    )


def evaluate_audio_grounding(
    model: SlotPredictor,
    charts: list[datasets.DdclChart],
    *,
    threshold: float = constants.THRESHOLD_05,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    tolerance_sec: float = timing_match.DEFAULT_TOLERANCE_SEC,
    seed: int = onset_null_baseline.DEFAULT_SEED,
) -> AudioGroundingReport:
    """Run ``none``, ``shuffle``, and ``zeros`` audio-corruption grounding checks.

    Corrupts ``beat_audio`` while leaving ``stream`` (``[meter, bpm]``) intact to
    measure how much slot and decoded ±20 ms skill depends on audio rather than
    metric templates.

    Args:
        model: PyTorch model with DDCL placement inputs.
        charts: Loaded beat-grid charts with BPM and onset times.
        threshold: Occupancy cutoff for slot F1, decoded timing, and flip rates.
        thresholds: Sweep for ``slot_f1_max``.
        tolerance_sec: Match window in seconds.
        seed: Base RNG seed for shuffling and null baselines.

    Returns:
        Audio-grounding ablation report across all corruption modes.
    """
    predictions_by_corruption: dict[str, list[np.ndarray]] = {}
    for kind in CORRUPTION_KINDS:
        corrupted_preds = [
            predict_chart_slots(
                model,
                corrupt_chart_audio(chart, kind, seed=seed + idx),
            )
            for idx, chart in enumerate(charts)
        ]
        predictions_by_corruption[kind] = corrupted_preds
    return grounding_report_from_predictions(
        charts,
        predictions_by_corruption,
        threshold=threshold,
        thresholds=thresholds,
        tolerance_sec=tolerance_sec,
        seed=seed,
    )


__all__ = [
    "AudioGroundingConditionReport",
    "AudioGroundingReport",
    "evaluate_audio_grounding",
    "grounding_report_from_predictions",
    "predict_chart_slots",
]
