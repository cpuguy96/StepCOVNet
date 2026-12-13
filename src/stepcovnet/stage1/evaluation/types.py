"""Shared evaluation datatypes, ``TorchSlotPredictor``, and slice helpers."""

from __future__ import annotations

import dataclasses
import typing

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.slot48 import eval as slot48_eval
from stepcovnet.stage1 import constants

CORRUPTION_KINDS = slot48_eval.CORRUPTION_KINDS
DEFAULT_GROUNDING_SEED = slot48_eval.DEFAULT_GROUNDING_SEED
DEFAULT_THRESHOLDS = slot48_eval.DEFAULT_THRESHOLDS
Slot48Counts = slot48_eval.Slot48Counts
Slot48EvalReport = slot48_eval.Slot48EvalReport
SlotPredictor = slot48_eval.SlotPredictor
corrupt_chart_audio = slot48_eval.corrupt_chart_audio
counts_at_threshold = slot48_eval.counts_at_threshold
shuffle_slot_null = slot48_eval.shuffle_slot_null
prediction_shift_stats = slot48_eval.prediction_shift_stats

SUBDIVISION_ORDER: tuple[str, ...] = (
    "quarter",
    "8th",
    "16th_off",
    "24th",
    "other",
)
METER_BUCKET_ORDER: tuple[str, ...] = ("<=8", "9-10", "11-12", "13+")
POSITION_SLICE_ORDER: tuple[str, ...] = (
    "intro_0_10",
    "body_10_90",
    "outro_90_100",
)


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
        micro_event_f1: ±20 ms event F1 of decoded slot centers vs GT onsets.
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
        event_f1_drop_shuffle: ``none.micro_event_f1 - shuffle.micro_event_f1``.
        event_f1_drop_zeros: ``none.micro_event_f1 - zeros.micro_event_f1``.
    """

    threshold: float
    tolerance_sec: float
    n_charts: int
    n_beats: int
    conditions: dict[str, AudioGroundingConditionReport]
    slot_f1_drop_shuffle: float
    slot_f1_drop_zeros: float
    event_f1_drop_shuffle: float
    event_f1_drop_zeros: float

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
            "event_f1_drop_shuffle": self.event_f1_drop_shuffle,
            "event_f1_drop_zeros": self.event_f1_drop_zeros,
            "conditions": {
                name: cond.as_dict() for name, cond in self.conditions.items()
            },
        }


class TorchSlotPredictor:
    """Adapter exposing a PyTorch model via :class:`SlotPredictor`.

    Args:
        model: PyTorch ITGPT placement model returning slot probabilities.
        device: Target compute device. Defaults to the model's parameter device.
        amp_dtype: Optional autocast dtype during inference (``None`` for fp32).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        device: torch.device | None = None,
        amp_dtype: torch.dtype | None = None,
    ) -> None:
        self.model = model
        if device is None:
            first_param = next(model.parameters(), None)
            self.device = (
                first_param.device if first_param is not None else torch.device("cpu")
            )
        else:
            self.device = device
        self.amp_dtype = amp_dtype

    @torch.no_grad()
    def predict(self, inputs: object, verbose: int = 0) -> np.ndarray:
        """Run inference in eval mode and return float32 NumPy probabilities.

        Args:
            inputs: Dictionary of NumPy arrays (``audio``, ``bpm``, ``difficulty``).
            verbose: Unused compatibility verbosity parameter.

        Returns:
            Float32 NumPy array of shape ``(batch, beats, 48)``.

        Raises:
            TypeError: If ``inputs`` is not a dict of array-like objects.
        """
        del verbose
        if not isinstance(inputs, dict):
            raise TypeError(
                f"Expected dict of NumPy inputs, got {type(inputs).__name__}"
            )
        was_training = self.model.training
        self.model.eval()
        try:
            target_audio_dtype = (
                self.amp_dtype if self.amp_dtype is not None else torch.float32
            )
            non_blocking = self.device.type == "cuda"
            tensor_inputs: dict[str, torch.Tensor] = {}
            for key, val in inputs.items():
                k = str(key)
                raw_t = (
                    torch.from_numpy(val)
                    if isinstance(val, np.ndarray)
                    else torch.as_tensor(val)
                )
                moved = raw_t.to(device=self.device, non_blocking=non_blocking)
                desired = target_audio_dtype if k == "audio" else torch.float32
                if moved.dtype != desired:
                    moved = moved.to(dtype=desired)
                tensor_inputs[k] = moved
            with runtime.autocast_context(self.device, self.amp_dtype):
                probs = self.model(tensor_inputs)
            return probs.detach().float().cpu().numpy()
        finally:
            if was_training:
                self.model.train()


def validate_eval_charts(
    charts: typing.Sequence[ddcl_datasets.DdclChart],
    *,
    max_beats: int | None = None,
    none_predictions: typing.Sequence[np.ndarray] | None = None,
) -> None:
    """Validate evaluation chart sequences and optional precomputed predictions.

    Args:
        charts: Evaluation charts sequence.
        max_beats: Optional maximum beat count allowed per chart.
        none_predictions: Optional precomputed predictions aligned with ``charts``.

    Raises:
        ValueError: If ``charts`` is empty, ``none_predictions`` length mismatches,
            or any chart exceeds ``max_beats``.
    """
    if not charts:
        raise ValueError("charts must be non-empty")
    if none_predictions is not None and len(none_predictions) != len(charts):
        raise ValueError(
            f"none_predictions length ({len(none_predictions)}) != "
            f"charts length ({len(charts)})"
        )
    if max_beats is not None:
        for chart in charts:
            if chart.n_beats > max_beats:
                raise ValueError(
                    f"chart {chart.song_key} has {chart.n_beats} beats > "
                    f"max_beats={max_beats}"
                )


def slice_metrics_dict(counts: Slot48Counts) -> dict[str, object]:
    """Convert pooled counts into a compact slice metrics dictionary.

    Args:
        counts: Pooled :class:`Slot48Counts` for one slice.

    Returns:
        JSON-serializable metrics with precision, recall, F1, and counts.
    """
    n_pred = counts.true_positives + counts.false_positives
    n_ref = counts.true_positives + counts.false_negatives
    precision = float(counts.true_positives) / float(n_pred) if n_pred > 0 else 0.0
    recall = float(counts.true_positives) / float(n_ref) if n_ref > 0 else 0.0
    return {
        "f1": counts.f_score,
        "precision": precision,
        "recall": recall,
        "tp": counts.true_positives,
        "fp": counts.false_positives,
        "fn": counts.false_negatives,
        "errors": counts.false_positives + counts.false_negatives,
        "n_pred": n_pred,
        "n_ref": n_ref,
    }


def meter_bucket(meter: int) -> str:
    """Map an integer chart meter into the canonical reporting bucket.

    Args:
        meter: Chart ``#METER`` integer.

    Returns:
        Bucket label (``<=8``, ``9-10``, ``11-12``, or ``13+``).
    """
    if meter <= 8:
        return "<=8"
    if meter <= 10:
        return "9-10"
    if meter <= 12:
        return "11-12"
    return "13+"


def add_counts(
    bucket: dict[str, list[int]],
    key: str,
    counts: Slot48Counts,
) -> None:
    """Accumulate TP/FP/FN totals into a named slice bucket.

    Args:
        bucket: Mutable mapping of slice key to ``[tp, fp, fn]``.
        key: Slice label.
        counts: Counts to add.
    """
    acc = bucket.setdefault(key, [0, 0, 0])
    acc[0] += counts.true_positives
    acc[1] += counts.false_positives
    acc[2] += counts.false_negatives


def subdivision_slot_map() -> dict[str, list[int]]:
    """Return canonical 48-slot column indices grouped by rhythmic subdivision."""
    subdiv_slots: dict[str, list[int]] = {
        "quarter": [0],
        "8th": [24],
        "16th_off": [12, 36],
        "24th": [8, 16, 32, 40],
    }
    covered = {idx for cols in subdiv_slots.values() for idx in cols}
    subdiv_slots["other"] = [
        idx for idx in range(constants.N_SLOTS) if idx not in covered
    ]
    return subdiv_slots


def finalize_slice_metrics(
    raw: dict[str, list[int]],
    order: tuple[str, ...] | None = None,
) -> dict[str, dict[str, object]]:
    """Convert accumulated ``[tp, fp, fn]`` slice totals into metric dicts.

    Args:
        raw: Mapping of slice label to ``[tp, fp, fn]``.
        order: Optional explicit key ordering; keys missing from ``raw`` are
            omitted. Defaults to lexicographical sort.

    Returns:
        Ordered mapping from slice label to :func:`slice_metrics_dict`.
    """
    keys = [k for k in order if k in raw] if order is not None else sorted(raw.keys())
    return {
        k: slice_metrics_dict(Slot48Counts(raw[k][0], raw[k][1], raw[k][2]))
        for k in keys
    }


__all__ = [
    "AudioGroundingConditionReport",
    "AudioGroundingReport",
    "CORRUPTION_KINDS",
    "DEFAULT_GROUNDING_SEED",
    "DEFAULT_THRESHOLDS",
    "METER_BUCKET_ORDER",
    "POSITION_SLICE_ORDER",
    "SUBDIVISION_ORDER",
    "Slot48Counts",
    "Slot48EvalReport",
    "SlotPredictor",
    "TorchSlotPredictor",
    "add_counts",
    "corrupt_chart_audio",
    "counts_at_threshold",
    "finalize_slice_metrics",
    "meter_bucket",
    "prediction_shift_stats",
    "shuffle_slot_null",
    "slice_metrics_dict",
    "subdivision_slot_map",
    "validate_eval_charts",
]
