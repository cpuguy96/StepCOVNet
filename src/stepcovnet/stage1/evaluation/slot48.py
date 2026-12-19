"""``M-slot48`` scoring, hold-event evaluation, and NPZ persistence."""

from __future__ import annotations

import os
import pathlib
import tempfile
import typing

import numpy as np
import torch
from torch import nn

from stepcovnet.core import hold_duration
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.slot48 import eval as slot48_eval
from stepcovnet.stage1 import constants
from stepcovnet.stage1.evaluation import predict, types


def _binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute tie-aware Mann-Whitney U AUROC (``NaN`` if single-class)."""
    y = np.asarray(labels, dtype=np.bool_).reshape(-1)
    s = np.asarray(scores).reshape(-1)
    n_pos = int(np.count_nonzero(y))
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="quicksort")
    s_sorted = s[order]
    y_sorted = y[order]
    is_diff = np.empty(s_sorted.size, dtype=np.bool_)
    is_diff[0] = True
    is_diff[1:] = s_sorted[1:] != s_sorted[:-1]
    starts = np.flatnonzero(is_diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = s_sorted.size
    midranks = 0.5 * (starts.astype(np.float64) + ends.astype(np.float64) + 1.0)
    pos_counts = np.add.reduceat(y_sorted.astype(np.int64), starts)
    rank_sum_pos = float(np.dot(midranks, pos_counts))
    u_pos = rank_sum_pos - 0.5 * float(n_pos * (n_pos + 1))
    return float(u_pos / float(n_pos * n_neg))


def score_hold_event_predictions(
    hs_preds: typing.Sequence[np.ndarray],
    he_preds: typing.Sequence[np.ndarray],
    charts: typing.Sequence[ddcl_datasets.DdclChart],
    *,
    threshold: float = constants.THRESHOLD_05,
    hold_dur_preds: typing.Sequence[np.ndarray] | None = None,
    jump_preds: typing.Sequence[np.ndarray] | None = None,
) -> dict[str, float]:
    """Compute pooled ``hold_start`` / ``hold_end`` F1, AUROC, and hold-dur metrics."""
    hs_tgts: list[np.ndarray] = []
    he_tgts: list[np.ndarray] = []
    active_tgts: list[np.ndarray] = []
    jump_tgts: list[np.ndarray] = []
    slot_tgts: list[np.ndarray] = []
    hdur_tgts: list[np.ndarray] = []
    for pred, chart in zip(hs_preds, charts, strict=True):
        n_beats = int(pred.shape[0])
        hs_tgts.append(
            chart.hold_start_slots[:n_beats]
            if chart.hold_start_slots is not None
            else np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
        )
        he_tgts.append(
            chart.hold_end_slots[:n_beats]
            if chart.hold_end_slots is not None
            else np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
        )
        active_slots = getattr(chart, "active_hold_slots", None)
        active_tgts.append(
            active_slots[:n_beats]
            if active_slots is not None
            else np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
        )
        jump_slots = getattr(chart, "jump_slots", None)
        jump_tgts.append(
            jump_slots[:n_beats]
            if jump_slots is not None
            else np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
        )
        slot_tgts.append(chart.slots[:n_beats])
        if hold_dur_preds is not None:
            hd = getattr(chart, "hold_dur_slots", None)
            hdur_tgts.append(
                hd[:n_beats]
                if hd is not None
                else np.full((n_beats, constants.N_SLOTS), -100, dtype=np.int64)
            )
    hs_arr = np.concatenate(hs_preds, axis=0)
    hs_tgt_arr = np.concatenate(hs_tgts, axis=0)
    he_arr = np.concatenate(he_preds, axis=0)
    he_tgt_arr = np.concatenate(he_tgts, axis=0)
    active_arr = np.concatenate(active_tgts, axis=0)
    jump_arr = np.concatenate(jump_tgts, axis=0)
    slot_arr = np.concatenate(slot_tgts, axis=0)
    hs_counts, hs_f1_max, hs_best_th = slot48_eval.sweep_slot_counts(
        hs_arr, hs_tgt_arr, threshold=threshold, thresholds=types.DEFAULT_THRESHOLDS
    )
    he_counts, he_f1_max, he_best_th = slot48_eval.sweep_slot_counts(
        he_arr, he_tgt_arr, threshold=threshold, thresholds=types.DEFAULT_THRESHOLDS
    )
    hs_pred = hs_counts.true_positives + hs_counts.false_positives
    hs_ref = hs_counts.true_positives + hs_counts.false_negatives
    he_pred = he_counts.true_positives + he_counts.false_positives
    he_ref = he_counts.true_positives + he_counts.false_negatives

    hs_pos_mask = hs_tgt_arr > 0.5
    he_pos_mask = he_tgt_arr > 0.5
    jump_mask = jump_arr > 0.5
    tap_mask = (slot_arr > 0.5) & (~hs_pos_mask) & (~jump_mask)
    active_or_end_mask = (active_arr > 0.5) | he_pos_mask
    jh_mask = hs_pos_mask | jump_mask

    metrics: dict[str, float] = {
        "hold_start_f1": hs_counts.f_score,
        "hold_start_f1_max": hs_f1_max,
        "hold_start_best_threshold": hs_best_th,
        "hold_start_precision": (
            float(hs_counts.true_positives) / float(hs_pred) if hs_pred > 0 else 0.0
        ),
        "hold_start_recall": (
            float(hs_counts.true_positives) / float(hs_ref) if hs_ref > 0 else 0.0
        ),
        "hold_start_tp": float(hs_counts.true_positives),
        "hold_start_fp": float(hs_counts.false_positives),
        "hold_start_fn": float(hs_counts.false_negatives),
        "hold_start_auroc": _binary_auroc(hs_arr, hs_pos_mask),
        "hold_end_f1": he_counts.f_score,
        "hold_end_f1_max": he_f1_max,
        "hold_end_best_threshold": he_best_th,
        "hold_end_precision": (
            float(he_counts.true_positives) / float(he_pred) if he_pred > 0 else 0.0
        ),
        "hold_end_recall": (
            float(he_counts.true_positives) / float(he_ref) if he_ref > 0 else 0.0
        ),
        "hold_end_tp": float(he_counts.true_positives),
        "hold_end_fp": float(he_counts.false_positives),
        "hold_end_fn": float(he_counts.false_negatives),
        "hold_end_auroc": _binary_auroc(he_arr, he_pos_mask),
        "hold_end_active_auroc": _binary_auroc(
            he_arr[active_or_end_mask], he_pos_mask[active_or_end_mask]
        )
        if np.any(active_or_end_mask)
        else float("nan"),
        "jump_vs_hold_start_auroc": _binary_auroc(hs_arr[jh_mask], hs_pos_mask[jh_mask])
        if np.any(jh_mask)
        else float("nan"),
        "hold_prob_mean_on_hs": (
            float(np.mean(hs_arr[hs_pos_mask])) if np.any(hs_pos_mask) else float("nan")
        ),
        "hold_prob_mean_on_jump": (
            float(np.mean(hs_arr[jump_mask])) if np.any(jump_mask) else float("nan")
        ),
        "hold_prob_mean_on_tap": (
            float(np.mean(hs_arr[tap_mask])) if np.any(tap_mask) else float("nan")
        ),
    }
    if hold_dur_preds is not None and hdur_tgts:
        hd_logits = np.concatenate(hold_dur_preds, axis=0).astype(np.float64)
        hd_tgt = np.concatenate(hdur_tgts, axis=0).astype(np.int64)
        valid_hd = hd_tgt >= 0
        if np.any(valid_hd):
            v_logits = hd_logits[valid_hd]
            v_tgt = hd_tgt[valid_hd]
            pred_cls = np.argmax(v_logits, axis=-1)
            metrics["hold_dur_top1_acc"] = float(np.mean(pred_cls == v_tgt))
            shifted = v_logits - np.max(v_logits, axis=-1, keepdims=True)
            exp_l = np.exp(shifted)
            probs = exp_l / np.sum(exp_l, axis=-1, keepdims=True)
            centers = np.asarray(hold_duration.HOLD_DUR_CENTERS_BEATS, dtype=np.float64)
            pred_beats = probs @ centers
            tgt_beats = centers[v_tgt]
            metrics["hold_dur_mae_beats"] = float(
                np.mean(np.abs(pred_beats - tgt_beats))
            )
    if jump_preds is not None:
        jmp_pred_arr = np.concatenate(jump_preds, axis=0)
        jmp_counts, jmp_f1_max, jmp_best_th = slot48_eval.sweep_slot_counts(
            jmp_pred_arr,
            jump_arr,
            threshold=threshold,
            thresholds=types.DEFAULT_THRESHOLDS,
        )
        onset_mask = slot_arr > 0.5
        metrics["jump_f1"] = jmp_counts.f_score
        metrics["jump_f1_max"] = jmp_f1_max
        metrics["jump_best_threshold"] = jmp_best_th
        metrics["jump_auroc"] = _binary_auroc(jmp_pred_arr, jump_mask)
        metrics["jump_on_onset_auroc"] = (
            _binary_auroc(jmp_pred_arr[onset_mask], jump_mask[onset_mask])
            if np.any(onset_mask)
            else float("nan")
        )
    return metrics


def evaluate_slot48(
    model: nn.Module | types.SlotPredictor,
    charts: list[ddcl_datasets.DdclChart],
    *,
    seed: int = 42,
    max_beats: int = constants.MAX_BEATS,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    batch_size: int = 1,
    pad_buckets: typing.Sequence[int] | None = None,
    none_predictions: typing.Sequence[np.ndarray] | None = None,
) -> types.Slot48EvalReport:
    """Pool ``M-slot48`` over full-chart ITGPT predictions.

    Args:
        model: Trained PyTorch placement model or :class:`SlotPredictor`.
        charts: Loaded val charts.
        seed: Null-shuffle seed.
        max_beats: Pad cap used at train time.
        device: Optional inference device.
        amp_dtype: Optional autocast dtype (default ``None`` / fp32).
        batch_size: Maximum charts per length-bucketed batch for ``nn.Module``.
        pad_buckets: Optional static pad bucket lengths.
        none_predictions: Optional precomputed predictions aligned with
            ``charts``.

    Returns:
        Pooled :class:`Slot48EvalReport`.

    Raises:
        ValueError: If ``charts`` is empty or ``none_predictions`` length
            mismatches ``charts``.
    """
    types.validate_eval_charts(charts, none_predictions=none_predictions)
    if none_predictions is not None:
        pred_parts = [np.asarray(arr, dtype=np.float32) for arr in none_predictions]
    else:
        pred_parts, _, _ = predict.predict_charts_slots_and_holds(
            model,
            charts,
            max_beats=max_beats,
            device=device,
            amp_dtype=amp_dtype,
            batch_size=batch_size,
            pad_buckets=pad_buckets,
            include_hold_probs=False,
        )
    tgt_parts = [
        chart.slots[: int(pred.shape[0])]
        for chart, pred in zip(charts, pred_parts, strict=True)
    ]
    return slot48_eval.score_slot48_predictions(
        pred_parts,
        tgt_parts,
        seed=seed,
        threshold_primary=constants.THRESHOLD_05,
        thresholds=types.DEFAULT_THRESHOLDS,
        citation="omalley2026itgpt",
        published_f1_at_05=constants.PUBLISHED_F1_AT_05_EXPANDED,
        published_f1_max=constants.PUBLISHED_F1_MAX_EXPANDED,
    )


def evaluate_slot48_and_holds(
    model: nn.Module,
    charts: list[ddcl_datasets.DdclChart],
    *,
    seed: int = 42,
    max_beats: int = constants.MAX_BEATS,
    difficulty_source: str | None = None,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    threshold: float = constants.THRESHOLD_05,
    batch_size: int = 1,
    pad_buckets: typing.Sequence[int] | None = None,
    hold_forward_fn: typing.Callable[
        [dict[str, torch.Tensor]],
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    ]
    | None = None,
) -> tuple[types.Slot48EvalReport, dict[str, float]]:
    """Evaluate ``M-slot48`` and hold-event metrics in a single forward pass.

    Args:
        model: Placement model (uses ``forward_with_hold_probs`` once when
            ``hold_event_head=True``).
        charts: Non-empty evaluation charts.
        seed: Null-shuffle seed.
        max_beats: Pad cap used at train time.
        difficulty_source: Optional override for chart difficulty conditioning.
        device: Inference device override.
        amp_dtype: Optional autocast dtype.
        threshold: Probability cutoff for hold-event metrics.
        batch_size: Maximum charts per length-bucketed forward pass.
        pad_buckets: Optional static pad bucket lengths.
        hold_forward_fn: Optional compiled ``forward_with_hold_probs`` callable.

    Returns:
        Tuple ``(slot48_report, hold_metrics)`` where ``hold_metrics`` is
        ``{}`` when ``hold_event_head`` is disabled.

    Raises:
        ValueError: If ``charts`` is empty.
    """
    types.validate_eval_charts(charts)
    unwrapped = getattr(model, "_orig_mod", model)
    pred_aux: dict[str, list[np.ndarray]] | None = (
        {}
        if (
            getattr(unwrapped, "use_hold_duration_head", False)
            or getattr(unwrapped, "hold_dur_head", None) is not None
            or getattr(unwrapped, "jump_event_head", False)
        )
        else None
    )
    pred_parts, hs_preds, he_preds = predict.predict_charts_slots_and_holds(
        model,
        charts,
        max_beats=max_beats,
        difficulty_source=difficulty_source,
        device=device,
        amp_dtype=amp_dtype,
        batch_size=batch_size,
        pad_buckets=pad_buckets,
        include_hold_probs=True,
        hold_forward_fn=hold_forward_fn,
        out_aux=pred_aux,
    )
    tgt_parts = [
        chart.slots[: int(pred.shape[0])]
        for chart, pred in zip(charts, pred_parts, strict=True)
    ]
    slot_report = slot48_eval.score_slot48_predictions(
        pred_parts,
        tgt_parts,
        seed=seed,
        threshold_primary=constants.THRESHOLD_05,
        thresholds=types.DEFAULT_THRESHOLDS,
        citation="omalley2026itgpt",
        published_f1_at_05=constants.PUBLISHED_F1_AT_05_EXPANDED,
        published_f1_max=constants.PUBLISHED_F1_MAX_EXPANDED,
    )
    hdur_preds = pred_aux.get("hold_dur_logits") if pred_aux is not None else None
    jump_preds = pred_aux.get("jump_probs") if pred_aux is not None else None
    hold_metrics = (
        score_hold_event_predictions(
            hs_preds,
            he_preds,
            charts,
            threshold=threshold,
            hold_dur_preds=hdur_preds,
            jump_preds=jump_preds,
        )
        if hs_preds is not None and he_preds is not None
        else {}
    )
    return slot_report, hold_metrics


def evaluate_hold_event_slots(
    model: nn.Module,
    charts: list[ddcl_datasets.DdclChart],
    *,
    max_beats: int = constants.MAX_BEATS,
    difficulty_source: str | None = None,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
    threshold: float = constants.THRESHOLD_05,
    batch_size: int = 1,
    pad_buckets: typing.Sequence[int] | None = None,
) -> dict[str, float]:
    """Evaluate 48-slot precision/recall/F1 for ``hold_start`` and ``hold_end``.

    Args:
        model: Placement model (returns ``{}`` if ``hold_event_head`` is False).
        charts: Evaluation charts.
        max_beats: Pad cap used at train time.
        difficulty_source: Optional override for chart difficulty conditioning.
        device: Inference device override.
        amp_dtype: Optional autocast dtype.
        threshold: Probability cutoff (default ``0.5``).
        batch_size: Maximum charts per length-bucketed forward pass.
        pad_buckets: Optional static pad bucket lengths.

    Returns:
        Dictionary with ``hold_start_{f1,precision,recall,tp,fp,fn}`` and
        ``hold_end_{f1,precision,recall,tp,fp,fn}``, or ``{}`` when disabled.
    """
    if not charts:
        return {}
    _, hs_preds, he_preds = predict.predict_charts_slots_and_holds(
        model,
        charts,
        max_beats=max_beats,
        difficulty_source=difficulty_source,
        device=device,
        amp_dtype=amp_dtype,
        batch_size=batch_size,
        pad_buckets=pad_buckets,
        include_hold_probs=True,
    )
    if hs_preds is None or he_preds is None:
        return {}
    return score_hold_event_predictions(hs_preds, he_preds, charts, threshold=threshold)


def save_val_probs_npz(
    path: str | os.PathLike[str],
    charts: typing.Sequence[ddcl_datasets.DdclChart],
    onset_probs: typing.Sequence[np.ndarray],
    *,
    hold_start_probs: typing.Sequence[np.ndarray] | None = None,
    hold_end_probs: typing.Sequence[np.ndarray] | None = None,
    beat_transition_probs: typing.Sequence[np.ndarray] | None = None,
    jump_probs: typing.Sequence[np.ndarray] | None = None,
) -> pathlib.Path:
    """Save compact float16 per-chart probabilities and metadata to ``.npz``.

    Stores concatenated per-beat arrays ``(total_beats, 48)`` alongside
    per-chart metadata (``n_beats``, ``chart_offsets``, ``song_keys``,
    ``difficulties``, ``meters``, ``target_density``) and optional
    ``beat_transition_probs`` ``(total_beats,)`` so ``np.load(...,
    allow_pickle=False)`` loads cleanly without pickled object arrays.

    Args:
        path: Output ``.npz`` file path.
        charts: Evaluated charts aligned with ``onset_probs``.
        onset_probs: Per-chart slot probabilities ``(n_beats_i, 48)``.
        hold_start_probs: Optional per-chart hold-start probabilities.
        hold_end_probs: Optional per-chart hold-end probabilities.
        beat_transition_probs: Optional per-chart repeat-pattern probabilities
            ``(n_beats_i,)`` (from ``sigmoid(beat_transition_logits)``).

    Returns:
        Written :class:`pathlib.Path`.

    Raises:
        ValueError: If ``charts`` is empty or sequence lengths mismatch.
    """
    types.validate_eval_charts(charts, none_predictions=onset_probs)
    if hold_start_probs is not None and len(hold_start_probs) != len(charts):
        raise ValueError(
            f"hold_start_probs length ({len(hold_start_probs)}) != charts length ({len(charts)})"
        )
    if hold_end_probs is not None and len(hold_end_probs) != len(charts):
        raise ValueError(
            f"hold_end_probs length ({len(hold_end_probs)}) != charts length ({len(charts)})"
        )
    if beat_transition_probs is not None and len(beat_transition_probs) != len(charts):
        raise ValueError(
            f"beat_transition_probs length ({len(beat_transition_probs)}) != "
            f"charts length ({len(charts)})"
        )

    n_beats_arr = np.asarray(
        [
            int(min(chart.n_beats, prob.shape[0]))
            for chart, prob in zip(charts, onset_probs, strict=True)
        ],
        dtype=np.int32,
    )
    chart_offsets = np.zeros(len(charts) + 1, dtype=np.int64)
    np.cumsum(n_beats_arr, out=chart_offsets[1:])
    onset_cat = np.concatenate(
        [
            np.asarray(prob[:n_b], dtype=np.float16)
            for prob, n_b in zip(onset_probs, n_beats_arr, strict=True)
        ],
        axis=0,
    )
    targets_cat = np.concatenate(
        [
            np.asarray(chart.slots[:n_b], dtype=np.float16)
            for chart, n_b in zip(charts, n_beats_arr, strict=True)
        ],
        axis=0,
    )
    target_density = np.asarray(
        [
            float(np.sum(chart.slots[:n_b])) / float(max(1, int(n_b)))
            for chart, n_b in zip(charts, n_beats_arr, strict=True)
        ],
        dtype=np.float32,
    )
    payload: dict[str, np.ndarray] = {
        "onset_probs": onset_cat,
        "targets": targets_cat,
        "song_keys": np.asarray([chart.song_key for chart in charts]),
        "difficulties": np.asarray([chart.difficulty for chart in charts]),
        "meters": np.asarray([int(chart.meter) for chart in charts], dtype=np.int32),
        "n_beats": n_beats_arr,
        "chart_offsets": chart_offsets,
        "target_density": target_density,
    }
    if hold_start_probs is not None:
        payload["hold_start_probs"] = np.concatenate(
            [
                np.asarray(prob[:n_b], dtype=np.float16)
                for prob, n_b in zip(hold_start_probs, n_beats_arr, strict=True)
            ],
            axis=0,
        )
    if hold_end_probs is not None:
        payload["hold_end_probs"] = np.concatenate(
            [
                np.asarray(prob[:n_b], dtype=np.float16)
                for prob, n_b in zip(hold_end_probs, n_beats_arr, strict=True)
            ],
            axis=0,
        )
    if beat_transition_probs is not None:
        payload["beat_transition_probs"] = np.concatenate(
            [
                np.asarray(prob[:n_b], dtype=np.float16).reshape(int(n_b))
                for prob, n_b in zip(beat_transition_probs, n_beats_arr, strict=True)
            ],
            axis=0,
        )
    if jump_probs is not None:
        if len(jump_probs) != len(charts):
            raise ValueError(
                f"jump_probs length ({len(jump_probs)}) != charts length ({len(charts)})"
            )
        payload["jump_probs"] = np.concatenate(
            [
                np.asarray(prob[:n_b], dtype=np.float16)
                for prob, n_b in zip(jump_probs, n_beats_arr, strict=True)
            ],
            axis=0,
        )
    out_path = pathlib.Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=out_path.parent,
        prefix=f".{out_path.stem}.",
        suffix=".tmp.npz",
        delete=False,
    ) as handle:
        tmp_path = pathlib.Path(handle.name)
    try:
        with tmp_path.open("wb") as handle:
            typing.cast(typing.Any, np.savez_compressed)(handle, **payload)
            handle.flush()
        tmp_path.replace(out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return out_path


def report_as_dict(
    report: types.Slot48EvalReport, *, weights: str
) -> dict[str, object]:
    """Serialize a report with ITGPT Table 2 citations.

    Args:
        report: Pooled ``M-slot48`` scores.
        weights: Checkpoint label (``last``, ``best``, ``best_slot_f1``, ``eval``).

    Returns:
        JSON-serializable mapping.
    """
    return slot48_eval.report_as_dict(
        report,
        weights=weights,
        citation="omalley2026itgpt",
        published_f1_at_05=constants.PUBLISHED_F1_AT_05_EXPANDED,
        published_f1_max=constants.PUBLISHED_F1_MAX_EXPANDED,
    )


__all__ = [
    "evaluate_hold_event_slots",
    "evaluate_slot48",
    "evaluate_slot48_and_holds",
    "report_as_dict",
    "save_val_probs_npz",
    "score_hold_event_predictions",
]
